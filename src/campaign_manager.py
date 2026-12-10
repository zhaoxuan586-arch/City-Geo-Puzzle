"""City/Campus Orienteering Campaign Manager (state persistence, visual check-in, scoring, completion hooks)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import secrets
import shlex
import subprocess
import threading
import time
from typing import Any, Callable
import urllib.request
import uuid

from fastapi import HTTPException

import main as analyzer_main
from src.pipeline import compute_image_dhash, dhash_hamming_distance
from src.ciphers import normalize_answer

logger = logging.getLogger("city_geo_puzzle.campaign")

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGNS_DIR = (
    Path(os.environ["CITY_GEO_CAMPAIGNS_DIR"]).expanduser()
    if os.environ.get("CITY_GEO_CAMPAIGNS_DIR", "").strip()
    else ROOT_DIR / "data" / "campaigns"
)
DEFAULT_OUTPUTS_DIR = ROOT_DIR / "outputs"

JOIN_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
BUILTIN_CAMPAIGN_IDS = frozenset({"sjtu_geometry_hunt", "puzzlecat_city_hunt"})
CAMPAIGN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,47}$")

MODE_LABELS_ZH = {
    "grid": "网格立面",
    "symmetry": "中轴对称",
    "circle": "圆环穹顶",
    "perspective": "纵深透视",
    "glyph": "象形汉字",
}

DEFAULT_SAMPLE_BY_MODE = {
    "grid": "data/images/grid/grid_001.jpg",
    "symmetry": "data/images/symmetry/symmetry_001.jpg",
    "circle": "data/images/circle/circle_001.jpg",
    "perspective": "data/images/perspective/perspective_001.jpg",
    "glyph": "data/images/glyph/glyph_001.jpg",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


DHASH_DUPLICATE_MAX_HAMMING = 8


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in meters between two WGS-84 coordinates."""
    earth_r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * earth_r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _extract_geo_fields(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Extract optional WGS-84 coordinates and geofence radius from checkpoint/meta config."""
    if not isinstance(cfg, dict):
        return {"lat": None, "lng": None, "geofence_m": 85}
    raw_lat = cfg.get("lat")
    raw_lng = cfg.get("lng")
    lat = float(raw_lat) if raw_lat is not None else None
    lng = float(raw_lng) if raw_lng is not None else None
    geofence_m = int(cfg.get("geofence_m", 85) or 85)
    return {"lat": lat, "lng": lng, "geofence_m": geofence_m}


class CampaignManager:
    """Manages orienteering campaign routes, persistent team sessions, visual check-in, and leaderboards."""

    def __init__(
        self,
        *,
        campaigns_dir: Path = DEFAULT_CAMPAIGNS_DIR,
        outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
        completion_cmd: str | None = None,
        completion_webhook_url: str | None = None,
        on_complete_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.campaigns_dir = Path(campaigns_dir).resolve()
        self.outputs_dir = Path(outputs_dir).resolve()
        self.state_dir = self.outputs_dir / "campaigns"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_path = self.state_dir / "sessions.json"
        self.last_event_path = self.state_dir / "last_completion_event.json"

        self.completion_cmd = completion_cmd if completion_cmd is not None else os.environ.get("CAMPAIGN_COMPLETE_CMD")
        self.completion_webhook_url = (
            completion_webhook_url
            if completion_webhook_url is not None
            else os.environ.get("CAMPAIGN_COMPLETE_WEBHOOK_URL")
        )
        self.on_complete_callback = on_complete_callback

        self._lock = threading.RLock()
        self._campaigns: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._subscribers: dict[str, list[queue.Queue]] = {}
        self.reload_campaigns()
        self._load_sessions()

    def reload_campaigns(self) -> None:
        loaded: dict[str, dict[str, Any]] = {}
        if self.campaigns_dir.is_dir():
            for fp in sorted(self.campaigns_dir.glob("*.json")):
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    cid = str(data.get("campaign_id") or fp.stem).strip()
                    if cid and isinstance(data.get("checkpoints"), list) and data["checkpoints"]:
                        data["campaign_id"] = cid
                        loaded[cid] = data
                except Exception as exc:
                    logger.warning("Failed to load campaign config %s: %s", fp, exc)
        self._campaigns = loaded

    def _load_sessions(self) -> None:
        if not self.sessions_path.is_file():
            self._sessions = {}
            return
        try:
            raw = json.loads(self.sessions_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._sessions = raw
                upgraded = False
                for sess in self._sessions.values():
                    if isinstance(sess, dict) and self._ensure_session_p1_fields(sess):
                        upgraded = True
                if upgraded:
                    self._save_sessions()
            else:
                self._sessions = {}
        except Exception as exc:
            logger.warning("Failed to read sessions.json: %s", exc)
            self._sessions = {}

    def _save_sessions(self) -> None:
        payload = json.dumps(self._sessions, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        analyzer_main._atomic_write(self.sessions_path, payload.encode("utf-8"))

    def _get_campaign_or_404(self, campaign_id: str) -> dict[str, Any]:
        camp = self._campaigns.get(str(campaign_id).strip())
        if camp is None:
            self.reload_campaigns()
            camp = self._campaigns.get(str(campaign_id).strip())
        if camp is None:
            raise HTTPException(status_code=404, detail=f"未找到定向路线：{campaign_id}")
        return camp

    def _get_session_or_404(self, session_id: str) -> dict[str, Any]:
        sess = self._sessions.get(str(session_id).strip())
        if sess is None:
            raise HTTPException(status_code=404, detail=f"未找到闯关队伍记录：{session_id}")
        return sess

    def list_campaigns(self) -> list[dict[str, Any]]:
        """Return public campaign overviews without leaking answers or fragment secrets."""
        result: list[dict[str, Any]] = []
        for cid, camp in self._campaigns.items():
            cps = []
            for idx, cp in enumerate(camp.get("checkpoints") or []):
                mode = str(cp.get("expected_mode", "grid"))
                cps.append(
                    {
                        "index": idx,
                        "id": cp.get("id", f"cp_{idx+1:02d}"),
                        "code": cp.get("code", f"ST-{idx+1:02d}"),
                        "name": cp.get("name", f"第 {idx+1} 站"),
                        "location_name": cp.get("location_name", ""),
                        "expected_mode": mode,
                        "expected_mode_label": MODE_LABELS_ZH.get(mode, mode),
                        "recommended_cipher": cp.get("recommended_cipher", "auto"),
                        **_extract_geo_fields(cp),
                    }
                )
            meta_geo = _extract_geo_fields(camp.get("meta_puzzle"))
            lb = self.get_leaderboard(cid)
            result.append(
                {
                    "campaign_id": cid,
                    "title": camp.get("title", cid),
                    "subtitle": camp.get("subtitle", ""),
                    "campus": camp.get("campus", ""),
                    "story_intro": camp.get("story_intro", ""),
                    "checkpoint_count": len(cps),
                    "checkpoints": cps,
                    "meta_title": (camp.get("meta_puzzle") or {}).get("title", "终极汇合关"),
                    "meta_lat": meta_geo["lat"],
                    "meta_lng": meta_geo["lng"],
                    "meta_geofence_m": meta_geo["geofence_m"],
                    "completed_teams": len(lb["entries"]),
                    "active_teams": lb["active_teams"],
                    "is_custom": cid not in BUILTIN_CAMPAIGN_IDS,
                }
            )
        return result

    def get_campaign_definition(self, campaign_id: str) -> dict[str, Any]:
        """Return full editable JSON definition of a campaign for the Route Builder."""
        with self._lock:
            camp = self._get_campaign_or_404(campaign_id)
            cid = str(camp.get("campaign_id") or campaign_id).strip()
            return {
                "campaign_id": cid,
                "is_custom": cid not in BUILTIN_CAMPAIGN_IDS,
                "definition": json.loads(json.dumps(camp, ensure_ascii=False)),
            }

    def save_custom_campaign(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate, normalize, atomically persist, and hot-reload a custom campaign."""
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="路线配置格式无效。")

        raw_cid = str(payload.get("campaign_id") or "").strip().lower()
        if not raw_cid:
            raw_cid = f"custom_{uuid.uuid4().hex[:8]}"
        else:
            raw_cid = re.sub(r"[^a-z0-9_-]+", "_", raw_cid).strip("_- ")[:48]
        if not CAMPAIGN_ID_RE.match(raw_cid):
            raise HTTPException(status_code=400, detail="路线 ID 需为 3~48 位小写字母、数字、下划线或连字符。")
        if raw_cid in BUILTIN_CAMPAIGN_IDS:
            raise HTTPException(status_code=400, detail="内置示范路线受保护，请修改为新的自定义路线 ID 后保存。")

        title = str(payload.get("title") or "").strip()[:60]
        if not title:
            raise HTTPException(status_code=400, detail="请填写路线主标题。")
        subtitle = str(payload.get("subtitle") or "").strip()[:100]
        campus = str(payload.get("campus") or "自定义城市场景").strip()[:60]
        story_intro = str(payload.get("story_intro") or "").strip()[:600]

        raw_cps = payload.get("checkpoints")
        if not isinstance(raw_cps, list) or not (2 <= len(raw_cps) <= 8):
            raise HTTPException(status_code=400, detail="自定义路线需包含 2 至 8 个定向站点。")

        def _opt_float(val: Any, lo: float, hi: float) -> float | None:
            if val is None or val == "":
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return round(f, 6) if (math.isfinite(f) and lo <= f <= hi) else None

        def _opt_fence(val: Any, default: int = 85) -> int:
            try:
                n = int(round(float(val)))
            except (TypeError, ValueError):
                return default
            return max(20, min(500, n))

        normalized_cps: list[dict[str, Any]] = []
        for idx, cp in enumerate(raw_cps):
            if not isinstance(cp, dict):
                raise HTTPException(status_code=400, detail=f"第 {idx + 1} 站配置格式错误。")
            mode = str(cp.get("expected_mode") or "grid").strip().lower()
            if mode not in MODE_LABELS_ZH:
                mode = "grid"
            cp_name = str(cp.get("name") or f"第 {idx + 1} 站").strip()[:48]
            loc_name = str(cp.get("location_name") or cp_name).strip()[:80]
            frag_char = str(cp.get("fragment_char") or f"密匙{idx + 1}").strip()[:16]
            frag_label = str(cp.get("fragment_label") or f"线索残片 {idx + 1} · {frag_char}").strip()[:48]
            sample_img = str(cp.get("sample_image") or DEFAULT_SAMPLE_BY_MODE.get(mode, "data/images/grid/grid_001.jpg")).strip()
            diff = str(cp.get("difficulty") or "normal").strip().lower()
            if diff not in {"easy", "normal", "hard"}:
                diff = "normal"
            try:
                clip_th = max(0.15, min(0.65, float(cp.get("clip_threshold", 0.28))))
            except (TypeError, ValueError):
                clip_th = 0.28
            cp_obj: dict[str, Any] = {
                "id": str(cp.get("id") or f"cp_{idx + 1:02d}").strip()[:24],
                "code": str(cp.get("code") or f"ST-{idx + 1:02d}").strip()[:12],
                "name": cp_name,
                "location_name": loc_name,
                "lat": _opt_float(cp.get("lat"), -90.0, 90.0),
                "lng": _opt_float(cp.get("lng"), -180.0, 180.0),
                "geofence_m": _opt_fence(cp.get("geofence_m"), 85),
                "expected_mode": mode,
                "recommended_cipher": str(cp.get("recommended_cipher") or "auto").strip()[:48] or "auto",
                "difficulty": diff,
                "genre": str(cp.get("genre") or "city_architecture").strip()[:48],
                "clip_threshold": round(clip_th, 3),
                "story_text": str(cp.get("story_text") or "").strip()[:500],
                "navigation_clue": str(cp.get("navigation_clue") or f"前往「{loc_name}」拍摄目标几何立面完成打卡。").strip()[:300],
                "sample_image": sample_img,
                "fragment_char": frag_char,
                "fragment_label": frag_label,
                "next_direction_clue": str(cp.get("next_direction_clue") or "").strip()[:300],
            }
            normalized_cps.append(cp_obj)

        raw_meta = payload.get("meta_puzzle") if isinstance(payload.get("meta_puzzle"), dict) else {}
        raw_answers = raw_meta.get("accepted_answers")
        if isinstance(raw_answers, str):
            answers = [x.strip() for x in re.split(r"[,，;；\n]+", raw_answers) if x.strip()]
        elif isinstance(raw_answers, list):
            answers = [str(x).strip() for x in raw_answers if str(x).strip()]
        else:
            answers = []
        if not answers:
            raise HTTPException(status_code=400, detail="请至少填写 1 个终极汇合关标准答案。")

        raw_hints = raw_meta.get("hints")
        if isinstance(raw_hints, str):
            hints = [x.strip() for x in raw_hints.splitlines() if x.strip()]
        elif isinstance(raw_hints, list):
            hints = [str(x).strip() for x in raw_hints if str(x).strip()]
        else:
            hints = []

        meta_obj: dict[str, Any] = {
            "title": str(raw_meta.get("title") or "终极星盘汇合").strip()[:60],
            "lat": _opt_float(raw_meta.get("lat"), -90.0, 90.0),
            "lng": _opt_float(raw_meta.get("lng"), -180.0, 180.0),
            "geofence_m": _opt_fence(raw_meta.get("geofence_m"), 100),
            "story_text": str(raw_meta.get("story_text") or "").strip()[:600],
            "riddle_prompt": str(raw_meta.get("riddle_prompt") or "结合前序站点收集的全部线索残片，推导出最终口令。").strip()[:400],
            "meta_shell": raw_meta.get("meta_shell") if isinstance(raw_meta.get("meta_shell"), dict) else None,
            "hints": hints[:6],
            "accepted_answers": answers[:12],
            "certificate_title": str(raw_meta.get("certificate_title") or f"《{title}》完赛认证").strip()[:60],
            "certificate_quote": str(raw_meta.get("certificate_quote") or "以几何测绘之眼，丈量城市脉络。").strip()[:160],
        }

        raw_scoring = payload.get("scoring") if isinstance(payload.get("scoring"), dict) else {}
        scoring = {
            "checkpoint_base_score": int(raw_scoring.get("checkpoint_base_score", 200)),
            "meta_base_score": int(raw_scoring.get("meta_base_score", 300)),
            "hint_penalty": int(raw_scoring.get("hint_penalty", raw_scoring.get("hint_score_penalty", 25))),
            "wrong_attempt_penalty": int(raw_scoring.get("wrong_attempt_penalty", 10)),
            "hint_time_penalty_sec": int(raw_scoring.get("hint_time_penalty_sec", raw_scoring.get("hint_penalty_sec", 60))),
        }

        normalized: dict[str, Any] = {
            "campaign_id": raw_cid,
            "title": title,
            "subtitle": subtitle,
            "campus": campus,
            "story_intro": story_intro,
            "scoring": scoring,
            "checkpoints": normalized_cps,
            "meta_puzzle": meta_obj,
        }

        with self._lock:
            self.campaigns_dir.mkdir(parents=True, exist_ok=True)
            target_path = self.campaigns_dir / f"{raw_cid}.json"
            raw_json = json.dumps(normalized, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            analyzer_main._atomic_write(target_path, raw_json.encode("utf-8"))
            self.reload_campaigns()
            return {
                "ok": True,
                "campaign_id": raw_cid,
                "is_custom": True,
                "definition": normalized,
                "campaigns": self.list_campaigns(),
            }

    def delete_custom_campaign(self, campaign_id: str) -> dict[str, Any]:
        """Delete a user-created custom campaign JSON and hot-reload."""
        cid = str(campaign_id or "").strip().lower()
        if cid in BUILTIN_CAMPAIGN_IDS:
            raise HTTPException(status_code=400, detail="内置示范路线不可删除。")
        if not CAMPAIGN_ID_RE.match(cid):
            raise HTTPException(status_code=400, detail="无效的路线 ID。")
        with self._lock:
            target_path = self.campaigns_dir / f"{cid}.json"
            if not target_path.is_file():
                raise HTTPException(status_code=404, detail=f"未找到自定义路线：{cid}")
            target_path.unlink()
            self.reload_campaigns()
            return {
                "ok": True,
                "deleted_campaign_id": cid,
                "campaigns": self.list_campaigns(),
            }

    def _generate_join_code(self, length: int = 6) -> str:
        existing = {str(s.get("join_code", "")).upper() for s in self._sessions.values() if isinstance(s, dict)}
        for _ in range(32):
            code = "".join(secrets.choice(JOIN_CODE_ALPHABET) for _ in range(length))
            if code not in existing:
                return code
        return uuid.uuid4().hex[:length].upper()

    def _ensure_session_p1_fields(self, session: dict[str, Any]) -> bool:
        changed = False
        if not session.get("join_code"):
            session["join_code"] = self._generate_join_code()
            changed = True
        if not isinstance(session.get("members"), list) or not session["members"]:
            session["members"] = [
                {
                    "name": "领队",
                    "role": "captain",
                    "joined_at": session.get("started_at") or _now_iso(),
                }
            ]
            changed = True
        if not isinstance(session.get("dispatches"), list):
            session["dispatches"] = []
            changed = True
        return changed

    def _subscriber_count(self, session_id: str) -> int:
        return len(self._subscribers.get(str(session_id).strip(), []))

    def subscribe_session(self, session_id: str) -> tuple[queue.Queue, dict[str, Any]]:
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            q: queue.Queue = queue.Queue(maxsize=64)
            self._subscribers.setdefault(session["session_id"], []).append(q)
            public_session = self._build_public_session(session, camp)
            return q, public_session

    def unsubscribe_session(self, session_id: str, sub_q: queue.Queue) -> None:
        with self._lock:
            sid = str(session_id).strip()
            subs = self._subscribers.get(sid)
            if not subs:
                return
            self._subscribers[sid] = [q for q in subs if q is not sub_q]
            if not self._subscribers[sid]:
                self._subscribers.pop(sid, None)

    def _publish_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(str(session_id).strip(), []))
        if not subs:
            return
        envelope = {
            "event": event_type,
            "timestamp": _now_iso(),
            "data": payload,
        }
        for q in subs:
            try:
                q.put_nowait(envelope)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(envelope)
                except Exception:
                    pass

    def start_session(
        self,
        campaign_id: str,
        team_name: str,
        member_name: str | None = None,
        session_mode: str = "practice",
    ) -> dict[str, Any]:
        cleaned_team = str(team_name or "").strip()
        if not cleaned_team:
            raise HTTPException(status_code=400, detail="请输入参赛队名后再开始定向闯关。")
        if len(cleaned_team) > 32:
            cleaned_team = cleaned_team[:32]
        captain_name = str(member_name or "").strip()[:24] or "领队"
        norm_mode = "official" if str(session_mode or "").strip().lower() == "official" else "practice"

        with self._lock:
            camp = self._get_campaign_or_404(campaign_id)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_id = f"camp_{stamp}_{uuid.uuid4().hex[:6]}"
            now_ts = time.time()
            now_iso = _now_iso()
            join_code = self._generate_join_code()
            session: dict[str, Any] = {
                "session_id": session_id,
                "join_code": join_code,
                "session_mode": norm_mode,
                "campaign_id": camp["campaign_id"],
                "team_name": cleaned_team,
                "members": [
                    {"name": captain_name, "role": "captain", "joined_at": now_iso}
                ],
                "dispatches": [],
                "started_at": now_iso,
                "started_ts": now_ts,
                "completed_at": None,
                "completed_ts": None,
                "current_stage_index": 0,
                "stage_status": "awaiting_checkin",
                "fragments": [],
                "checkpoints": {},
                "meta_puzzle": {
                    "solved": False,
                    "solved_at": None,
                    "hints_used": 0,
                    "wrong_attempts": 0,
                    "score_earned": 0,
                },
                "total_hints_used": 0,
                "total_wrong_attempts": 0,
                "score_penalty": 0,
                "time_penalty_sec": 0,
                "score": 0,
                "completed": False,
                "elapsed_sec": 0.0,
                "effective_elapsed_sec": 0.0,
            }
            self._sessions[session_id] = session
            self._save_sessions()
            return self._build_public_session(session, camp)

    def join_session(self, join_code: str, member_name: str = "") -> dict[str, Any]:
        cleaned_code = str(join_code or "").strip().upper()
        if not cleaned_code:
            raise HTTPException(status_code=400, detail="请输入 6 位队伍邀请码。")
        cleaned_member = str(member_name or "").strip()[:24]

        with self._lock:
            target: dict[str, Any] | None = None
            for sess in self._sessions.values():
                if not isinstance(sess, dict):
                    continue
                self._ensure_session_p1_fields(sess)
                if str(sess.get("join_code", "")).upper() == cleaned_code:
                    target = sess
                    break
            if target is None:
                raise HTTPException(status_code=404, detail=f"未找到邀请码为 {cleaned_code} 的闯关队伍，请核对后重试。")

            camp = self._get_campaign_or_404(target["campaign_id"])
            members = target.setdefault("members", [])
            member_display = cleaned_member or f"队员 {len(members) + 1}"
            existing_names = {str(m.get("name", "")).strip() for m in members}
            added = False
            if member_display not in existing_names:
                members.append({"name": member_display, "role": "member", "joined_at": _now_iso()})
                added = True
                self._save_sessions()
            public_session = self._build_public_session(target, camp)

        self._publish_event(
            target["session_id"],
            "member_joined",
            {
                "member_name": member_display,
                "added": added,
                "session": public_session,
            },
        )
        return public_session

    def broadcast_message(self, session_id: str, *, sender: str = "领队", message: str) -> dict[str, Any]:
        cleaned_msg = str(message or "").strip()
        if not cleaned_msg:
            raise HTTPException(status_code=400, detail="请输入要广播的战术指令或提示内容。")
        if len(cleaned_msg) > 240:
            cleaned_msg = cleaned_msg[:240]
        cleaned_sender = str(sender or "领队").strip()[:24] or "领队"

        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            self._ensure_session_p1_fields(session)
            dispatch = {
                "id": uuid.uuid4().hex[:8],
                "sender": cleaned_sender,
                "message": cleaned_msg,
                "sent_at": _now_iso(),
            }
            dispatches = session.setdefault("dispatches", [])
            dispatches.append(dispatch)
            if len(dispatches) > 20:
                session["dispatches"] = dispatches[-20:]
            self._save_sessions()
            public_session = self._build_public_session(session, camp)

        self._publish_event(
            session["session_id"],
            "gm_broadcast",
            {"dispatch": dispatch, "session": public_session},
        )
        return {"ok": True, "dispatch": dispatch, "session": public_session}

    def skip_stage(self, session_id: str, *, reason: str = "") -> dict[str, Any]:
        cleaned_reason = str(reason or "").strip()[:120] or "领队/房主手动放行"
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            self._ensure_session_p1_fields(session)
            checkpoints_cfg = camp.get("checkpoints") or []
            total_cp = len(checkpoints_cfg)
            cur_idx = int(session.get("current_stage_index", 0))

            if session.get("completed"):
                raise HTTPException(status_code=400, detail="该队伍已完成全部定向关卡，无需放行。")
            if cur_idx >= total_cp:
                raise HTTPException(status_code=400, detail="当前已处于终极汇合关，请直接提交终极口令。")

            cp_cfg = checkpoints_cfg[cur_idx]
            prev_cp_state = (session.get("checkpoints") or {}).get(str(cur_idx)) or {}
            now_iso = _now_iso()
            session.setdefault("checkpoints", {})[str(cur_idx)] = {
                **prev_cp_state,
                "checked_in": True,
                "checkin_at": prev_cp_state.get("checkin_at") or now_iso,
                "solved": True,
                "solved_at": now_iso,
                "skipped": True,
                "skip_reason": cleaned_reason,
                "score_earned": 0,
            }
            frag_record = {
                "index": cur_idx,
                "char": str(cp_cfg.get("fragment_char", "")),
                "label": str(cp_cfg.get("fragment_label", f"残片 {cur_idx + 1}")),
                "checkpoint_name": str(cp_cfg.get("name", "")),
                "unlocked_at": now_iso,
                "skipped": True,
            }
            existing_indices = {int(f["index"]) for f in session.get("fragments") or []}
            if cur_idx not in existing_indices:
                session.setdefault("fragments", []).append(frag_record)
                session["fragments"].sort(key=lambda item: int(item["index"]))

            next_idx = cur_idx + 1
            session["current_stage_index"] = next_idx
            session["stage_status"] = "awaiting_checkin" if next_idx < total_cp else "meta_active"
            raw_elapsed, eff_elapsed = self._compute_live_elapsed(session)
            session["elapsed_sec"] = raw_elapsed
            session["effective_elapsed_sec"] = eff_elapsed
            self._save_sessions()
            public_session = self._build_public_session(session, camp)

        self._publish_event(
            session["session_id"],
            "stage_skipped",
            {
                "stage_index": cur_idx,
                "checkpoint_name": cp_cfg.get("name", f"第 {cur_idx + 1} 站"),
                "reason": cleaned_reason,
                "awarded_fragment": frag_record,
                "meta_unlocked": next_idx >= total_cp,
                "session": public_session,
            },
        )
        return {
            "ok": True,
            "skipped_stage_index": cur_idx,
            "reason": cleaned_reason,
            "awarded_fragment": frag_record,
            "meta_unlocked": next_idx >= total_cp,
            "message": f"已放行第 {cur_idx + 1} 站「{cp_cfg.get('name', '')}」（得分 +0），获得残片「{frag_record['char']}」。",
            "session": public_session,
        }

    def get_session_replay(self, session_id: str) -> dict[str, Any]:
        """Return a spoiler-safe expedition replay timeline, route distance, and poster payload."""
        with self._lock:
            sess = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(sess["campaign_id"])
            self._ensure_session_p1_fields(sess)
            raw_elapsed, eff_elapsed = self._compute_live_elapsed(sess)
            checkpoints_cfg = camp.get("checkpoints") or []
            cp_states = sess.get("checkpoints") or {}
            cur_idx = int(sess.get("current_stage_index", 0))
            completed = bool(sess.get("completed", False))

            timeline: list[dict[str, Any]] = []
            geo_points: list[tuple[float, float]] = []
            for idx, cp_cfg in enumerate(checkpoints_cfg):
                st = cp_states.get(str(idx)) or {}
                mode = str(cp_cfg.get("expected_mode", "grid"))
                geo = _extract_geo_fields(cp_cfg)
                is_skipped = bool(st.get("skipped", False))
                is_solved = bool(st.get("solved", False))
                if is_skipped:
                    status = "skipped"
                elif is_solved:
                    status = "solved"
                elif idx == cur_idx and not completed:
                    status = "in_progress"
                else:
                    status = "locked"

                unlocked = is_solved or is_skipped
                if unlocked and geo["lat"] is not None and geo["lng"] is not None:
                    geo_points.append((float(geo["lat"]), float(geo["lng"])))

                gps_info = st.get("gps") if isinstance(st.get("gps"), dict) else None
                timeline.append(
                    {
                        "index": idx,
                        "code": cp_cfg.get("code", f"ST-{idx + 1:02d}"),
                        "name": cp_cfg.get("name", f"第 {idx + 1} 站"),
                        "location_name": cp_cfg.get("location_name", ""),
                        "expected_mode": mode,
                        "expected_mode_label": MODE_LABELS_ZH.get(mode, mode),
                        "status": status,
                        "score_earned": int(st.get("score_earned", 0)) if unlocked else 0,
                        "hints_used": int(st.get("hints_used", 0)),
                        "wrong_attempts": int(st.get("wrong_attempts", 0)),
                        "fragment_char": cp_cfg.get("fragment_char", "") if unlocked else None,
                        "gps_distance_m": gps_info.get("distance_m") if gps_info else None,
                        "lat": geo["lat"],
                        "lng": geo["lng"],
                        "solved_at": st.get("solved_at") or st.get("skipped_at"),
                    }
                )

            meta_cfg = camp.get("meta_puzzle") or {}
            meta_geo = _extract_geo_fields(meta_cfg)
            if completed and meta_geo["lat"] is not None and meta_geo["lng"] is not None:
                geo_points.append((float(meta_geo["lat"]), float(meta_geo["lng"])))

            total_distance_m = 0.0
            for i in range(1, len(geo_points)):
                total_distance_m += _haversine_meters(
                    geo_points[i - 1][0], geo_points[i - 1][1],
                    geo_points[i][0], geo_points[i][1],
                )

            rank: int | None = None
            if completed:
                lb = self.get_leaderboard(camp["campaign_id"])
                for entry in lb.get("entries") or []:
                    if entry.get("session_id") == sess["session_id"]:
                        rank = int(entry.get("rank", 0)) or None
                        break

            return {
                "session_id": sess["session_id"],
                "campaign_id": camp["campaign_id"],
                "campaign_title": camp.get("title", ""),
                "campus": camp.get("campus", ""),
                "team_name": sess.get("team_name", ""),
                "join_code": sess.get("join_code", ""),
                "members": list(sess.get("members") or []),
                "completed": completed,
                "score": int(sess.get("score", 0)),
                "elapsed_sec": raw_elapsed,
                "effective_elapsed_sec": eff_elapsed,
                "rank": rank,
                "total_distance_m": round(total_distance_m, 1),
                "started_at": sess.get("started_at"),
                "completed_at": sess.get("completed_at"),
                "certificate_title": meta_cfg.get("certificate_title", f"《{camp.get('title', '')}》完赛认证"),
                "certificate_quote": meta_cfg.get("certificate_quote", "以几何测绘之眼，丈量城市脉络。"),
                "meta_lat": meta_geo["lat"],
                "meta_lng": meta_geo["lng"],
                "timeline": timeline,
            }

    def list_sessions_overview(self, campaign_id: str) -> dict[str, Any]:
        with self._lock:
            camp = self._get_campaign_or_404(campaign_id)
            checkpoints_cfg = camp.get("checkpoints") or []
            total_cp = len(checkpoints_cfg)
            rows: list[dict[str, Any]] = []
            for sess in self._sessions.values():
                if not isinstance(sess, dict) or sess.get("campaign_id") != camp["campaign_id"]:
                    continue
                self._ensure_session_p1_fields(sess)
                raw_elapsed, eff_elapsed = self._compute_live_elapsed(sess)
                cur_idx = int(sess.get("current_stage_index", 0))
                if sess.get("completed"):
                    stage_label = "已通关"
                elif cur_idx >= total_cp:
                    stage_label = "终极汇合关"
                else:
                    cp_name = checkpoints_cfg[cur_idx].get("name", f"第 {cur_idx + 1} 站")
                    stage_label = f"第 {cur_idx + 1}/{total_cp} 站 · {cp_name}"
                rows.append(
                    {
                        "session_id": sess["session_id"],
                        "join_code": sess.get("join_code", ""),
                        "team_name": sess.get("team_name", ""),
                        "member_count": len(sess.get("members") or []),
                        "online_subscribers": self._subscriber_count(sess["session_id"]),
                        "current_stage_index": cur_idx,
                        "total_checkpoints": total_cp,
                        "stage_label": stage_label,
                        "stage_status": sess.get("stage_status", "awaiting_checkin"),
                        "completed": bool(sess.get("completed", False)),
                        "score": int(sess.get("score", 0)),
                        "elapsed_sec": raw_elapsed,
                        "effective_elapsed_sec": eff_elapsed,
                        "started_at": sess.get("started_at"),
                        "completed_at": sess.get("completed_at"),
                        "_started_ts": float(sess.get("started_ts") or 0.0),
                    }
                )
            rows.sort(key=lambda r: (r["completed"], -r["score"], -r["_started_ts"]))
            clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
            return {
                "campaign_id": camp["campaign_id"],
                "campaign_title": camp.get("title", ""),
                "total_sessions": len(clean_rows),
                "active_sessions": sum(1 for r in clean_rows if not r["completed"]),
                "completed_sessions": sum(1 for r in clean_rows if r["completed"]),
                "sessions": clean_rows,
            }

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            return self._build_public_session(session, camp)

    def _compute_live_elapsed(self, session: dict[str, Any]) -> tuple[float, float]:
        if session.get("completed") and session.get("completed_ts") is not None:
            raw_elapsed = max(0.0, float(session["completed_ts"]) - float(session["started_ts"]))
        else:
            raw_elapsed = max(0.0, time.time() - float(session["started_ts"]))
        raw_elapsed = round(raw_elapsed, 2)
        effective = round(raw_elapsed + float(session.get("time_penalty_sec", 0)), 2)
        return raw_elapsed, effective

    def _build_certificate(self, session: dict[str, Any], camp: dict[str, Any]) -> dict[str, Any]:
        meta = camp.get("meta_puzzle") or {}
        checkpoints_cfg = camp.get("checkpoints") or []
        trophy_wall = []
        for idx, cp in enumerate(checkpoints_cfg):
            cp_state = (session.get("checkpoints") or {}).get(str(idx)) or {}
            trophy_wall.append(
                {
                    "index": idx,
                    "code": cp.get("code", f"ST-{idx+1:02d}"),
                    "name": cp.get("name", f"第 {idx+1} 站"),
                    "location_name": cp.get("location_name", ""),
                    "expected_mode": cp.get("expected_mode", "grid"),
                    "expected_mode_label": MODE_LABELS_ZH.get(str(cp.get("expected_mode", "")), ""),
                    "fragment_char": cp.get("fragment_char", ""),
                    "photo_url": cp_state.get("photo_url"),
                    "diagnostic_url": cp_state.get("diagnostic_url"),
                    "cipher_display_name": cp_state.get("cipher_display_name"),
                    "score_earned": cp_state.get("score_earned", 0),
                }
            )
        elapsed_sec, effective_elapsed = self._compute_live_elapsed(session)
        return {
            "title": meta.get("certificate_title", f"《{camp.get('title', '几何定向')} · 电子通关证书》"),
            "quote": meta.get("certificate_quote", "以几何之眼，丈量城市与校园的诗意秩序。"),
            "campaign_title": camp.get("title", ""),
            "team_name": session.get("team_name", ""),
            "session_id": session.get("session_id", ""),
            "score": session.get("score", 0),
            "elapsed_sec": elapsed_sec,
            "effective_elapsed_sec": effective_elapsed,
            "total_hints_used": session.get("total_hints_used", 0),
            "completed_at": session.get("completed_at"),
            "fragments": [f.get("char", "") for f in (session.get("fragments") or [])],
            "trophy_wall": trophy_wall,
        }

    def _build_public_session(self, session: dict[str, Any], camp: dict[str, Any]) -> dict[str, Any]:
        self._ensure_session_p1_fields(session)
        checkpoints_cfg = camp.get("checkpoints") or []
        total_cp = len(checkpoints_cfg)
        cur_idx = int(session.get("current_stage_index", 0))
        elapsed_sec, effective_elapsed = self._compute_live_elapsed(session)

        # Build node progress array (4 checkpoints + 1 meta)
        nodes: list[dict[str, Any]] = []
        cp_states = session.get("checkpoints") or {}
        for idx, cp in enumerate(checkpoints_cfg):
            st = cp_states.get(str(idx)) or {}
            if st.get("solved"):
                node_status = "completed"
            elif idx == cur_idx and not session.get("completed"):
                node_status = "current"
            else:
                node_status = "locked"
            nodes.append(
                {
                    "index": idx,
                    "code": cp.get("code", f"ST-{idx+1:02d}"),
                    "name": cp.get("name", f"第 {idx+1} 站"),
                    "location_name": cp.get("location_name", ""),
                    "expected_mode": cp.get("expected_mode", "grid"),
                    "expected_mode_label": MODE_LABELS_ZH.get(str(cp.get("expected_mode", "")), ""),
                    "status": node_status,
                    "checked_in": bool(st.get("checked_in", False)),
                    "solved": bool(st.get("solved", False)),
                    "photo_url": st.get("photo_url"),
                    "score_earned": st.get("score_earned", 0),
                    **_extract_geo_fields(cp),
                }
            )
        meta_cfg = camp.get("meta_puzzle") or {}
        meta_status = "completed" if session.get("completed") else ("current" if cur_idx >= total_cp else "locked")
        nodes.append(
            {
                "index": total_cp,
                "code": "META",
                "name": meta_cfg.get("title", "终极汇合关"),
                "location_name": "终极星盘汇合点",
                "expected_mode": "meta",
                "expected_mode_label": "终极汇合",
                "status": meta_status,
                "checked_in": cur_idx >= total_cp,
                "solved": bool(session.get("completed", False)),
                "photo_url": None,
                "score_earned": (session.get("meta_puzzle") or {}).get("score_earned", 0),
                **_extract_geo_fields(meta_cfg),
            }
        )

        # Current checkpoint payload (only current or unlocked info — never leak future fragment_char or answers)
        current_checkpoint: dict[str, Any] | None = None
        previous_direction_clue: str | None = None
        if cur_idx > 0 and cur_idx <= total_cp:
            previous_direction_clue = checkpoints_cfg[cur_idx - 1].get("next_direction_clue")

        if cur_idx < total_cp and not session.get("completed"):
            cp = checkpoints_cfg[cur_idx]
            st = cp_states.get(str(cur_idx)) or {}
            mode = str(cp.get("expected_mode", "grid"))
            sample_rel = cp.get("sample_image")
            sample_url = f"/{sample_rel.lstrip('/')}" if sample_rel else None
            current_checkpoint = {
                "index": cur_idx,
                "id": cp.get("id", f"cp_{cur_idx+1:02d}"),
                "code": cp.get("code", f"ST-{cur_idx+1:02d}"),
                "name": cp.get("name", f"第 {cur_idx+1} 站"),
                "location_name": cp.get("location_name", ""),
                **_extract_geo_fields(cp),
                "expected_mode": mode,
                "expected_mode_label": MODE_LABELS_ZH.get(mode, mode),
                "recommended_cipher": cp.get("recommended_cipher", "auto"),
                "story_text": cp.get("story_text", ""),
                "navigation_clue": cp.get("navigation_clue", ""),
                "sample_path": sample_rel,
                "sample_url": sample_url,
                "checked_in": bool(st.get("checked_in", False)),
                "card_url": st.get("card_url"),
                "role_a_card_url": st.get("role_a_card_url"),
                "role_b_card_url": st.get("role_b_card_url"),
                "coop_links": (
                    {
                        "role_a_url": st.get("role_a_card_url"),
                        "role_b_url": st.get("role_b_card_url"),
                        "single_page_role_a_url": f"{st.get('card_url')}?role=a" if st.get("card_url") else None,
                        "single_page_role_b_url": f"{st.get('card_url')}?role=b" if st.get("card_url") else None,
                    }
                    if (st.get("role_a_card_url") and st.get("role_b_card_url"))
                    else None
                ),
                "puzzle_id": st.get("puzzle_id"),
                "photo_url": st.get("photo_url"),
                "diagnostic_url": st.get("diagnostic_url"),
                "cipher_display_name": st.get("cipher_display_name"),
                "riddle_title": st.get("riddle_title"),
                "verification": st.get("verification"),
                "hints_used": int(st.get("hints_used", 0)),
                "wrong_attempts": int(st.get("wrong_attempts", 0)),
            }

        # Meta-puzzle payload (only exposed when all checkpoints are solved!)
        meta_public: dict[str, Any] | None = None
        if cur_idx >= total_cp:
            all_meta_hints = list(meta_cfg.get("hints") or [])
            revealed_meta_cnt = max(0, min(len(all_meta_hints), int((session.get("meta_puzzle") or {}).get("hints_used", 0))))
            meta_public = {
                "title": meta_cfg.get("title", "终极汇合关"),
                "story_text": meta_cfg.get("story_text", ""),
                "riddle_prompt": meta_cfg.get("riddle_prompt", ""),
                "meta_shell": meta_cfg.get("meta_shell"),
                "hints": all_meta_hints[:revealed_meta_cnt],
                "total_hints": len(all_meta_hints),
                "solved": bool(session.get("completed", False)),
                "hints_used": revealed_meta_cnt,
                "wrong_attempts": int((session.get("meta_puzzle") or {}).get("wrong_attempts", 0)),
            }

        # Fragment inventory slots (fixed length = total_cp)
        unlocked_map = {int(f["index"]): f for f in (session.get("fragments") or [])}
        fragment_slots = []
        for idx in range(total_cp):
            if idx in unlocked_map:
                f = unlocked_map[idx]
                fragment_slots.append(
                    {
                        "index": idx,
                        "unlocked": True,
                        "char": f.get("char", ""),
                        "label": f.get("label", ""),
                        "checkpoint_name": f.get("checkpoint_name", ""),
                    }
                )
            else:
                fragment_slots.append(
                    {
                        "index": idx,
                        "unlocked": False,
                        "char": "?",
                        "label": f"残片 {idx + 1}",
                        "checkpoint_name": checkpoints_cfg[idx].get("name", ""),
                    }
                )

        sid = session["session_id"]
        join_code = str(session.get("join_code", "")).upper()
        dispatches = list(session.get("dispatches") or [])
        return {
            "session_id": sid,
            "join_code": join_code,
            "session_mode": str(session.get("session_mode") or "practice"),
            "members": list(session.get("members") or []),
            "online_subscribers": self._subscriber_count(sid),
            "dispatches": dispatches,
            "latest_dispatch": dispatches[-1] if dispatches else None,
            "team_join_urls": {
                "invite": f"/?tab=campaign&join={join_code}",
                "role_a": f"/?tab=campaign&session={sid}&role=a",
                "role_b": f"/?tab=campaign&session={sid}&role=b",
            },
            "campaign_id": session["campaign_id"],
            "campaign_title": camp.get("title", ""),
            "campaign_subtitle": camp.get("subtitle", ""),
            "story_intro": camp.get("story_intro", ""),
            "team_name": session["team_name"],
            "started_at": session["started_at"],
            "started_ts": session["started_ts"],
            "completed_at": session.get("completed_at"),
            "current_stage_index": cur_idx,
            "total_checkpoints": total_cp,
            "stage_status": session.get("stage_status", "awaiting_checkin"),
            "completed": bool(session.get("completed", False)),
            "score": int(session.get("score", 0)),
            "total_hints_used": int(session.get("total_hints_used", 0)),
            "total_wrong_attempts": int(session.get("total_wrong_attempts", 0)),
            "score_penalty": int(session.get("score_penalty", 0)),
            "time_penalty_sec": int(session.get("time_penalty_sec", 0)),
            "elapsed_sec": elapsed_sec,
            "effective_elapsed_sec": effective_elapsed,
            "nodes": nodes,
            "fragments": fragment_slots,
            "previous_direction_clue": previous_direction_clue,
            "current_checkpoint": current_checkpoint,
            "meta_puzzle": meta_public,
            "certificate": self._build_certificate(session, camp) if session.get("completed") else None,
        }

    def checkin_stage(
        self,
        session_id: str,
        *,
        puzzle_service: Any,
        image_path: Path,
        source_rel_path: str,
        lenient: bool = False,
        cipher_override: str | None = None,
        user_lat: float | None = None,
        user_lng: float | None = None,
        gps_accuracy_m: float | None = None,
        is_sample: bool = False,
        force_recheck: bool = False,
    ) -> dict[str, Any]:
        """Verify field photo against current checkpoint's expected geometry; generate live puzzle card if passed.

        Runs heavy CV/CLIP inference OUTSIDE self._lock so concurrent teams are never blocked,
        enforces official-mode rules (no sample photos / no lenient override), and handles duplicate
        same-stage check-ins idempotently.
        """
        photo_sha256 = _file_sha256(image_path)
        photo_dhash = compute_image_dhash(image_path)

        # Phase 1 (short lock): validate state, mode rules, idempotency, and snapshot immutable inputs
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            checkpoints_cfg = camp.get("checkpoints") or []
            cur_idx = int(session.get("current_stage_index", 0))
            sess_mode = str(session.get("session_mode") or "practice")

            if session.get("completed"):
                raise HTTPException(status_code=400, detail="该队伍已完成全部定向闯关。")
            if cur_idx >= len(checkpoints_cfg):
                raise HTTPException(status_code=400, detail="已集齐全部点位碎片，请直接作答终极汇合谜题。")

            if sess_mode == "official":
                if is_sample:
                    raise HTTPException(status_code=400, detail="正式计分模式禁止使用内置样图打卡，请现场拍摄真实建筑照片。")
                if cipher_override and str(cipher_override).strip().lower() not in ("", "auto", "asymmetric_coop"):
                    raise HTTPException(status_code=403, detail="正式计分模式不允许手动指定玩法。")
                lenient = False

            existing_cp = (session.get("checkpoints") or {}).get(str(cur_idx)) or {}
            if (
                not force_recheck
                and not cipher_override
                and session.get("stage_status") == "puzzle_active"
                and existing_cp.get("puzzle_id")
                and existing_cp.get("card_url")
                and not existing_cp.get("solved")
            ):
                public_session = self._build_public_session(session, camp)
                return {
                    "passed": True,
                    "idempotent": True,
                    "card_url": existing_cp.get("card_url"),
                    "puzzle": {
                        "puzzle_id": existing_cp.get("puzzle_id"),
                        "card_url": existing_cp.get("card_url"),
                        "cipher": existing_cp.get("cipher"),
                        "cipher_display_name": existing_cp.get("cipher_display_name"),
                        "riddle_title": existing_cp.get("riddle_title"),
                    },
                    "diagnostics": existing_cp.get("verification") or {},
                    "session": public_session,
                }

            cp = dict(checkpoints_cfg[cur_idx])
            expected_mode = str(cp.get("expected_mode", "grid"))
            clip_threshold = float(cp.get("clip_threshold", 0.28))
            cp_geo = _extract_geo_fields(cp)
            chosen_cipher = str(cipher_override or cp.get("recommended_cipher") or "auto").strip().lower()
            cp_difficulty = str(cp.get("difficulty") or "normal").strip().lower()
            cp_genre = str(cp.get("genre") or "all").strip().lower()

            # Cross-station duplicate photo anti-cheat check (exact SHA-256 + perceptual dHash Hamming distance)
            duplicate_station: tuple[int, str, str, int | None] | None = None
            for idx_str, st in (session.get("checkpoints") or {}).items():
                if str(idx_str) == str(cur_idx):
                    continue
                match_kind: str | None = None
                hamming_dist: int | None = None
                if st.get("photo_sha256") and st.get("photo_sha256") == photo_sha256:
                    match_kind = "exact_sha256"
                    hamming_dist = 0
                elif photo_dhash and st.get("photo_dhash"):
                    try:
                        dist = dhash_hamming_distance(str(st["photo_dhash"]), photo_dhash)
                        if dist <= DHASH_DUPLICATE_MAX_HAMMING:
                            match_kind = "perceptual_dhash"
                            hamming_dist = dist
                    except ValueError:
                        pass
                if match_kind is not None:
                    prev_idx = int(idx_str)
                    prev_name = (
                        checkpoints_cfg[prev_idx].get("name", f"第 {prev_idx + 1} 站")
                        if 0 <= prev_idx < len(checkpoints_cfg)
                        else f"第 {prev_idx + 1} 站"
                    )
                    duplicate_station = (prev_idx, str(prev_name), match_kind, hamming_dist)
                    break

            if duplicate_station is not None and not lenient:
                prev_idx, prev_name, match_kind, hamming_dist = duplicate_station
                dup_desc = (
                    f"与第 {prev_idx + 1} 站「{prev_name}」照片视觉高度相似（dHash 汉明距离={hamming_dist}）"
                    if match_kind == "perceptual_dhash"
                    else f"已在第 {prev_idx + 1} 站「{prev_name}」打卡使用过"
                )
                reason = (
                    f"视觉防作弊拦截：该照片{dup_desc}，"
                    f"禁止跨站点重复上传或截图复用同一张照片。请前往本站现场重新拍摄。"
                )
                diagnostics = {
                    "expected_mode": expected_mode,
                    "geometry_status": "duplicate_photo",
                    "geometry_reliable": False,
                    "strict_passed": False,
                    "passed": False,
                    "duplicate_photo": True,
                    "duplicate_match_kind": match_kind,
                    "duplicate_dhash_distance": hamming_dist,
                    "duplicate_station_index": prev_idx,
                    "duplicate_station_name": prev_name,
                    "photo_sha256": photo_sha256,
                    "photo_dhash": photo_dhash,
                    "lenient_mode": False,
                    "lenient_override": False,
                    "reason": reason,
                }
                return {
                    "passed": False,
                    "reason": reason,
                    "diagnostics": diagnostics,
                    "session": self._build_public_session(session, camp),
                }

        # Phase 2 (UNLOCKED): heavy visual verification & puzzle generation
        verification = puzzle_service.verify_checkin_geometry(
            image_path=image_path,
            expected_mode=expected_mode,
            clip_threshold=clip_threshold,
        )
        verification["photo_sha256"] = photo_sha256
        verification["photo_dhash"] = photo_dhash
        verification["duplicate_photo"] = duplicate_station is not None

        if (
            user_lat is not None
            and user_lng is not None
            and cp_geo["lat"] is not None
            and cp_geo["lng"] is not None
        ):
            dist_m = round(_haversine_meters(float(user_lat), float(user_lng), float(cp_geo["lat"]), float(cp_geo["lng"])), 1)
            geofence_m = int(cp_geo["geofence_m"])
            verification["gps"] = {
                "user_lat": round(float(user_lat), 6),
                "user_lng": round(float(user_lng), 6),
                "accuracy_m": round(float(gps_accuracy_m), 1) if gps_accuracy_m is not None else None,
                "distance_m": dist_m,
                "geofence_m": geofence_m,
                "within_geofence": bool(dist_m <= geofence_m),
            }

        enforce_geo = (
            sess_mode == "official"
            and cp_geo["lat"] is not None
            and cp_geo["lng"] is not None
            and (
                bool(cp.get("enforce_geofence", False))
                or os.environ.get("CITY_GEO_ENFORCE_GEOFENCE", "").strip() == "1"
            )
        )
        gps_failed_reason: str | None = None
        if enforce_geo:
            gps_info = verification.get("gps")
            if not isinstance(gps_info, dict):
                gps_failed_reason = "正式模式已启用地理围栏校验，请允许浏览器获取 GPS 定位后再打卡。"
            elif not gps_info.get("within_geofence"):
                gps_failed_reason = (
                    f"地理围栏未通过：当前定位距本站约 {gps_info['distance_m']:.0f} m"
                    f"（允许半径 {gps_info['geofence_m']} m），请抵达点位附近再拍照打卡。"
                )

        strict_passed = (
            bool(verification.get("strict_passed", False))
            and (duplicate_station is None)
            and (gps_failed_reason is None)
        )
        passed = strict_passed or bool(lenient)
        verification["lenient_mode"] = bool(lenient)
        verification["lenient_override"] = bool(lenient and not strict_passed)
        verification["geofence_enforced"] = enforce_geo
        verification["passed"] = passed

        if not passed:
            if gps_failed_reason:
                reason = gps_failed_reason
            else:
                expected_label = MODE_LABELS_ZH.get(expected_mode, expected_mode)
                pred_mode = verification.get("clip_predicted_mode")
                pred_label = MODE_LABELS_ZH.get(str(pred_mode), str(pred_mode)) if pred_mode else "其他结构"
                tip = "请重新对准建筑主体拍摄。" if sess_mode == "official" else "请重新对准建筑主体拍摄，或开启演示「宽容模式」打卡。"
                reason = (
                    f"视觉打卡未通过：本站需要拍摄「{expected_label} ({expected_mode})」结构，"
                    f"但当前照片识别偏向「{pred_label}」且几何可靠度不足。{tip}"
                )
            verification["reason"] = reason
            with self._lock:
                session = self._get_session_or_404(session_id)
                camp = self._get_campaign_or_404(session["campaign_id"])
                pub = self._build_public_session(session, camp)
            return {
                "passed": False,
                "reason": reason,
                "diagnostics": verification,
                "session": pub,
            }

        puzzle = puzzle_service.generate_puzzle(
            image_path=image_path,
            source_rel_path=source_rel_path,
            mode=expected_mode,
            cipher=chosen_cipher,
            genre=cp_genre,
            difficulty=cp_difficulty,
            full_diagnostic=False,
            strip_solution=True,
        )

        base_reason = (
            "课堂演示宽容模式打卡通过，已根据现场照片生成专属谜题卡。"
            if verification["lenient_override"]
            else f"视觉验真通过（{MODE_LABELS_ZH.get(expected_mode, expected_mode)}结构匹配），已实时生成专属谜题卡！"
        )
        gps_meta = verification.get("gps")
        if isinstance(gps_meta, dict) and gps_meta.get("distance_m") is not None:
            dist_str = f"{gps_meta['distance_m']:.0f}m"
            fence_str = f"{gps_meta.get('geofence_m', 85)}m"
            gps_note = (
                f"（GPS 围栏校验通过：距点位 {dist_str} ≤ {fence_str}）"
                if gps_meta.get("within_geofence")
                else f"（GPS 距点位约 {dist_str}，超出 {fence_str} 围栏，已按视觉打卡放行）"
            )
            verification["reason"] = base_reason + gps_note
        else:
            verification["reason"] = base_reason

        # Phase 3 (short lock): commit generated puzzle atomically (re-checking concurrent race)
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            existing_after = (session.get("checkpoints") or {}).get(str(cur_idx)) or {}
            if (
                not force_recheck
                and not cipher_override
                and session.get("stage_status") == "puzzle_active"
                and existing_after.get("puzzle_id")
                and existing_after.get("card_url")
                and not existing_after.get("solved")
            ):
                public_session = self._build_public_session(session, camp)
                return {
                    "passed": True,
                    "idempotent": True,
                    "card_url": existing_after.get("card_url"),
                    "puzzle": {
                        "puzzle_id": existing_after.get("puzzle_id"),
                        "card_url": existing_after.get("card_url"),
                        "cipher": existing_after.get("cipher"),
                        "cipher_display_name": existing_after.get("cipher_display_name"),
                        "riddle_title": existing_after.get("riddle_title"),
                    },
                    "diagnostics": existing_after.get("verification") or {},
                    "session": public_session,
                }

            session.setdefault("checkpoints", {})[str(cur_idx)] = {
                "checked_in": True,
                "checkin_at": _now_iso(),
                "photo_url": puzzle.get("source_url"),
                "photo_rel_path": source_rel_path,
                "photo_sha256": photo_sha256,
                "photo_dhash": photo_dhash,
                "diagnostic_url": puzzle.get("diagnostic_url"),
                "puzzle_id": puzzle.get("puzzle_id"),
                "card_url": puzzle.get("card_url"),
                "role_a_card_url": puzzle.get("role_a_card_url"),
                "role_b_card_url": puzzle.get("role_b_card_url"),
                "cipher": puzzle.get("cipher"),
                "cipher_display_name": puzzle.get("cipher_display_name"),
                "riddle_title": puzzle.get("riddle_title"),
                "verification": verification,
                "solved": False,
                "solved_at": None,
                "hints_used": int(existing_after.get("hints_used", 0)),
                "wrong_attempts": int(existing_after.get("wrong_attempts", 0)),
                "score_earned": 0,
            }
            session["stage_status"] = "puzzle_active"
            self._save_sessions()
            public_session = self._build_public_session(session, camp)
            self._publish_event(
                session["session_id"],
                "checkin_passed",
                {
                    "stage_index": cur_idx,
                    "checkpoint_name": cp.get("name", f"第 {cur_idx + 1} 站"),
                    "card_url": puzzle.get("card_url"),
                    "session": public_session,
                },
            )

            return {
                "passed": True,
                "card_url": puzzle.get("card_url"),
                "puzzle": puzzle,
                "diagnostics": verification,
                "session": public_session,
            }

    def request_hint(
        self,
        session_id: str,
        *,
        stage: str = "auto",
        count: int | None = None,
    ) -> dict[str, Any]:
        """Server-side monotonic hint tracking and progressive meta-hint reveal."""
        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            checkpoints_cfg = camp.get("checkpoints") or []
            total_cp = len(checkpoints_cfg)
            cur_idx = int(session.get("current_stage_index", 0))
            is_meta = (stage == "meta") or (cur_idx >= total_cp)

            if is_meta:
                if cur_idx < total_cp:
                    raise HTTPException(status_code=400, detail="尚未集齐全部碎片，终极关提示暂未解锁。")
                all_meta_hints = list((camp.get("meta_puzzle") or {}).get("hints") or [])
                meta_state = session.setdefault("meta_puzzle", {"hints_used": 0, "wrong_attempts": 0})
                prev_cnt = int(meta_state.get("hints_used", 0))
                target_cnt = prev_cnt + 1 if count is None else int(count)
                new_cnt = max(prev_cnt, min(len(all_meta_hints), target_cnt))
                meta_state["hints_used"] = new_cnt
                self._save_sessions()
                public_session = self._build_public_session(session, camp)
                revealed_hint = all_meta_hints[new_cnt - 1] if 0 < new_cnt <= len(all_meta_hints) else None
                self._publish_event(
                    session["session_id"],
                    "hint_revealed",
                    {"stage": "meta", "hints_used": new_cnt, "total_hints": len(all_meta_hints), "session": public_session},
                )
                return {
                    "ok": True,
                    "stage": "meta",
                    "hints_used": new_cnt,
                    "total_hints": len(all_meta_hints),
                    "hint": revealed_hint,
                    "session": public_session,
                }

            cp_state = (session.get("checkpoints") or {}).get(str(cur_idx))
            if not cp_state or not cp_state.get("puzzle_id"):
                raise HTTPException(status_code=400, detail="请先完成当前点位打卡再查看提示。")
            prev_cnt = int(cp_state.get("hints_used", 0))
            target_cnt = prev_cnt + 1 if count is None else int(count)
            new_cnt = max(prev_cnt, min(3, max(0, target_cnt)))
            cp_state["hints_used"] = new_cnt
            self._save_sessions()
            public_session = self._build_public_session(session, camp)
            return {
                "ok": True,
                "stage": "checkpoint",
                "hints_used": new_cnt,
                "session": public_session,
            }

    def solve_stage(
        self,
        session_id: str,
        *,
        puzzle_service: Any,
        answer: str,
        hints_used: int = 0,
        stage: str = "auto",
    ) -> dict[str, Any]:
        """Submit answer for current checkpoint puzzle or meta-puzzle, update score/fragments/leaderboard."""
        cleaned_input = str(answer or "").strip()
        if not cleaned_input:
            raise HTTPException(status_code=400, detail="请先输入答案后再提交。")
        safe_hints = max(0, min(3, int(hints_used or 0)))

        with self._lock:
            session = self._get_session_or_404(session_id)
            camp = self._get_campaign_or_404(session["campaign_id"])
            scoring = camp.get("scoring") or {}
            cp_base = int(scoring.get("checkpoint_base_score", 200))
            meta_base = int(scoring.get("meta_base_score", 200))
            hint_pen = int(scoring.get("hint_penalty", scoring.get("hint_score_penalty", 25)))
            wrong_pen = int(scoring.get("wrong_attempt_penalty", 10))
            hint_time_pen = int(scoring.get("hint_time_penalty_sec", scoring.get("hint_penalty_sec", 30)))

            checkpoints_cfg = camp.get("checkpoints") or []
            total_cp = len(checkpoints_cfg)
            cur_idx = int(session.get("current_stage_index", 0))

            if session.get("completed"):
                return {
                    "passed": True,
                    "completed": True,
                    "stage_type": "completed",
                    "message": "该队伍已经完成全部关卡！",
                    "certificate": self._build_certificate(session, camp),
                    "leaderboard": self.get_leaderboard(camp["campaign_id"]),
                    "session": self._build_public_session(session, camp),
                }

            is_meta = (stage == "meta") or (cur_idx >= total_cp)

            if not is_meta:
                cp_cfg = checkpoints_cfg[cur_idx]
                cp_state = (session.get("checkpoints") or {}).get(str(cur_idx))
                if not cp_state or not cp_state.get("puzzle_id"):
                    raise HTTPException(status_code=400, detail="请先在当前点位拍照视觉打卡并生成谜题卡。")

                cp_state["hints_used"] = max(int(cp_state.get("hints_used", 0)), safe_hints)
                verdict = puzzle_service.verify_answer(str(cp_state["puzzle_id"]), cleaned_input)
                if not verdict.get("passed"):
                    cp_state["wrong_attempts"] = int(cp_state.get("wrong_attempts", 0)) + 1
                    session["total_wrong_attempts"] = int(session.get("total_wrong_attempts", 0)) + 1
                    self._save_sessions()
                    return {
                        "passed": False,
                        "completed": False,
                        "stage_type": "checkpoint",
                        "message": verdict.get("message") or "答案不正确，请重新核对实景几何特征与密文。",
                        "session": self._build_public_session(session, camp),
                    }

                # Checkpoint solved!
                hints_here = int(cp_state.get("hints_used", 0))
                wrongs_here = int(cp_state.get("wrong_attempts", 0))
                penalty_here = hints_here * hint_pen + wrongs_here * wrong_pen
                earned = max(50, cp_base - penalty_here)

                cp_state["solved"] = True
                cp_state["solved_at"] = _now_iso()
                cp_state["score_earned"] = earned

                session["total_hints_used"] = int(session.get("total_hints_used", 0)) + hints_here
                session["score_penalty"] = int(session.get("score_penalty", 0)) + penalty_here
                session["time_penalty_sec"] = int(session.get("time_penalty_sec", 0)) + hints_here * hint_time_pen
                session["score"] = int(session.get("score", 0)) + earned

                frag_record = {
                    "index": cur_idx,
                    "char": str(cp_cfg.get("fragment_char", "")),
                    "label": str(cp_cfg.get("fragment_label", f"残片 {cur_idx + 1}")),
                    "checkpoint_name": str(cp_cfg.get("name", "")),
                    "unlocked_at": _now_iso(),
                }
                existing_indices = {int(f["index"]) for f in session.get("fragments") or []}
                if cur_idx not in existing_indices:
                    session.setdefault("fragments", []).append(frag_record)
                    session["fragments"].sort(key=lambda item: int(item["index"]))

                next_idx = cur_idx + 1
                session["current_stage_index"] = next_idx
                session["stage_status"] = "awaiting_checkin" if next_idx < total_cp else "meta_active"
                raw_elapsed, eff_elapsed = self._compute_live_elapsed(session)
                session["elapsed_sec"] = raw_elapsed
                session["effective_elapsed_sec"] = eff_elapsed
                self._save_sessions()
                public_session = self._build_public_session(session, camp)
                self._publish_event(
                    session["session_id"],
                    "stage_solved",
                    {
                        "stage_index": cur_idx,
                        "score_earned": earned,
                        "awarded_fragment": frag_record,
                        "meta_unlocked": next_idx >= total_cp,
                        "session": public_session,
                    },
                )

                return {
                    "passed": True,
                    "completed": False,
                    "stage_type": "checkpoint",
                    "score_earned": earned,
                    "awarded_fragment": frag_record,
                    "next_direction_clue": cp_cfg.get("next_direction_clue", ""),
                    "meta_unlocked": next_idx >= total_cp,
                    "message": (
                        f"点位解密成功！获得残片「{frag_record['char']}」（+{earned} 分）。"
                        + ("四枚残片已全部集齐，终极汇合关已激活！" if next_idx >= total_cp else "下一站导航线索已解锁！")
                    ),
                    "session": public_session,
                }

            # Meta-puzzle verification
            if cur_idx < total_cp:
                raise HTTPException(status_code=400, detail="请先完成全部前置点位并集齐所有碎片。")

            meta_cfg = camp.get("meta_puzzle") or {}
            meta_state = session.setdefault("meta_puzzle", {})
            meta_state["hints_used"] = max(int(meta_state.get("hints_used", 0)), safe_hints)

            accepted = {normalize_answer(a) for a in (meta_cfg.get("accepted_answers") or []) if str(a).strip()}
            submitted_norm = normalize_answer(cleaned_input)
            if submitted_norm not in accepted:
                meta_state["wrong_attempts"] = int(meta_state.get("wrong_attempts", 0)) + 1
                session["total_wrong_attempts"] = int(session.get("total_wrong_attempts", 0)) + 1
                self._save_sessions()
                return {
                    "passed": False,
                    "completed": False,
                    "stage_type": "meta",
                    "message": "终极口令不正确，请结合收集到的四枚残片与校史线索再次推演。",
                    "session": self._build_public_session(session, camp),
                }

            # Meta-puzzle solved -> campaign complete!
            hints_here = int(meta_state.get("hints_used", 0))
            wrongs_here = int(meta_state.get("wrong_attempts", 0))
            penalty_here = hints_here * hint_pen + wrongs_here * wrong_pen
            earned = max(60, meta_base - penalty_here)

            meta_state["solved"] = True
            meta_state["solved_at"] = _now_iso()
            meta_state["score_earned"] = earned

            session["total_hints_used"] = int(session.get("total_hints_used", 0)) + hints_here
            session["score_penalty"] = int(session.get("score_penalty", 0)) + penalty_here
            session["time_penalty_sec"] = int(session.get("time_penalty_sec", 0)) + hints_here * hint_time_pen
            session["score"] = int(session.get("score", 0)) + earned
            session["completed"] = True
            session["stage_status"] = "completed"
            session["completed_at"] = _now_iso()
            session["completed_ts"] = time.time()
            raw_elapsed, eff_elapsed = self._compute_live_elapsed(session)
            session["elapsed_sec"] = raw_elapsed
            session["effective_elapsed_sec"] = eff_elapsed
            self._save_sessions()

            leaderboard = self.get_leaderboard(camp["campaign_id"])
            certificate = self._build_certificate(session, camp)
            completion_event = self.on_campaign_complete(session, camp=camp, leaderboard=leaderboard)
            public_session = self._build_public_session(session, camp)
            self._publish_event(
                session["session_id"],
                "campaign_completed",
                {
                    "score_earned": earned,
                    "certificate": certificate,
                    "leaderboard": leaderboard,
                    "session": public_session,
                },
            )

            return {
                "passed": True,
                "completed": True,
                "stage_type": "meta",
                "score_earned": earned,
                "message": f"恭喜「{session['team_name']}」完美通关《{camp.get('title', '')}》！",
                "certificate": certificate,
                "leaderboard": leaderboard,
                "completion_event": completion_event,
                "session": public_session,
            }

    def get_leaderboard(self, campaign_id: str, session_mode: str = "all") -> dict[str, Any]:
        """Return real-time ranked leaderboard sorted by score DESC, effective_elapsed_sec ASC."""
        mode_filter = str(session_mode or "all").strip().lower()
        if mode_filter not in ("all", "official", "practice"):
            mode_filter = "all"
        with self._lock:
            camp = self._get_campaign_or_404(campaign_id)
            completed_rows: list[dict[str, Any]] = []
            active_count = 0
            for sess in self._sessions.values():
                if sess.get("campaign_id") != camp["campaign_id"]:
                    continue
                s_mode = str(sess.get("session_mode") or "practice")
                if mode_filter != "all" and s_mode != mode_filter:
                    continue
                if sess.get("completed"):
                    raw_elapsed, eff_elapsed = self._compute_live_elapsed(sess)
                    completed_rows.append(
                        {
                            "session_id": sess["session_id"],
                            "team_name": sess["team_name"],
                            "session_mode": s_mode,
                            "score": int(sess.get("score", 0)),
                            "elapsed_sec": raw_elapsed,
                            "effective_elapsed_sec": eff_elapsed,
                            "total_hints_used": int(sess.get("total_hints_used", 0)),
                            "total_wrong_attempts": int(sess.get("total_wrong_attempts", 0)),
                            "completed_at": sess.get("completed_at"),
                            "_completed_ts": float(sess.get("completed_ts") or 0.0),
                        }
                    )
                else:
                    active_count += 1

            completed_rows.sort(
                key=lambda r: (-r["score"], r["effective_elapsed_sec"], r["_completed_ts"])
            )
            entries = []
            for rank_idx, row in enumerate(completed_rows, start=1):
                clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
                clean_row["rank"] = rank_idx
                entries.append(clean_row)

            return {
                "campaign_id": camp["campaign_id"],
                "campaign_title": camp.get("title", ""),
                "session_mode": mode_filter,
                "total_completed": len(entries),
                "active_teams": active_count,
                "entries": entries,
            }

    def on_campaign_complete(
        self,
        session_record: dict[str, Any],
        *,
        camp: dict[str, Any] | None = None,
        leaderboard: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Completion hook: writes outputs/campaigns/last_completion_event.json and triggers optional cmd/webhook.

        Designed for seamless integration with OpenClaw / hardware peripherals (e.g. celebratory LEDs,
        thermal certificate printer, robot arm bell, or Discord/Feishu bot).
        """
        campaign_cfg = camp or self._campaigns.get(str(session_record.get("campaign_id", ""))) or {}
        lb = leaderboard or self.get_leaderboard(str(session_record.get("campaign_id", "")))
        rank = next(
            (e["rank"] for e in lb.get("entries", []) if e.get("session_id") == session_record.get("session_id")),
            None,
        )
        cp_photos = [
            cp_state.get("photo_url")
            for _, cp_state in sorted((session_record.get("checkpoints") or {}).items(), key=lambda kv: int(kv[0]))
            if cp_state.get("photo_url")
        ]
        event_payload: dict[str, Any] = {
            "event": "campaign_completed",
            "timestamp": _now_iso(),
            "campaign_id": session_record.get("campaign_id"),
            "campaign_title": campaign_cfg.get("title", ""),
            "session_id": session_record.get("session_id"),
            "team_name": session_record.get("team_name"),
            "rank": rank,
            "score": int(session_record.get("score", 0)),
            "elapsed_sec": float(session_record.get("elapsed_sec", 0.0)),
            "effective_elapsed_sec": float(session_record.get("effective_elapsed_sec", 0.0)),
            "total_hints_used": int(session_record.get("total_hints_used", 0)),
            "fragments": [f.get("char", "") for f in (session_record.get("fragments") or [])],
            "checkpoint_photos": cp_photos,
        }

        payload_bytes = (json.dumps(event_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        analyzer_main._atomic_write(self.last_event_path, payload_bytes)

        if self.on_complete_callback is not None:
            try:
                self.on_complete_callback(event_payload)
            except Exception as exc:
                logger.warning("on_complete_callback failed: %s", exc)

        if self.completion_cmd:
            self._dispatch_completion_cmd(self.completion_cmd, event_payload)

        if self.completion_webhook_url:
            self._dispatch_completion_webhook(self.completion_webhook_url, payload_bytes)

        return event_payload

    def _dispatch_completion_cmd(self, cmd_str: str, event_payload: dict[str, Any]) -> None:
        def _run() -> None:
            try:
                args = shlex.split(cmd_str)
                env = os.environ.copy()
                env["CAMPAIGN_EVENT_FILE"] = str(self.last_event_path)
                env["CAMPAIGN_TEAM_NAME"] = str(event_payload.get("team_name", ""))
                env["CAMPAIGN_SCORE"] = str(event_payload.get("score", 0))
                subprocess.run(args, env=env, timeout=15, check=False)
            except Exception as exc:
                logger.warning("Completion command failed: %s", exc)

        threading.Thread(target=_run, daemon=True).start()

    def _dispatch_completion_webhook(self, url: str, payload_bytes: bytes) -> None:
        def _post() -> None:
            try:
                req = urllib.request.Request(
                    url,
                    data=payload_bytes,
                    headers={"Content-Type": "application/json; charset=utf-8"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8):
                    pass
            except Exception as exc:
                logger.warning("Completion webhook POST failed: %s", exc)

        threading.Thread(target=_post, daemon=True).start()
