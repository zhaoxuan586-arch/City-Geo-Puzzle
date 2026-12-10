(function () {
  // -------------------- Toast, Admin Token & Image Compression --------------------
  const toastBox = document.getElementById("toastBox");
  let toastTimer = null;
  function showToast(msg) {
    toastBox.textContent = msg;
    toastBox.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastBox.classList.remove("show"), 3600);
  }

  function escapeHtml(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getCurrentTheme() {
    return document.documentElement.getAttribute("data-theme") === "daylight" ? "daylight" : "dark";
  }

  function syncIframeTheme(frame, mode) {
    if (!frame) return;
    const theme = mode === "daylight" ? "daylight" : "dark";
    try {
      if (frame.contentDocument && frame.contentDocument.documentElement) {
        frame.contentDocument.documentElement.setAttribute("data-theme", theme);
      }
    } catch (_) {}
    try {
      if (frame.contentWindow) {
        frame.contentWindow.postMessage(
          { type: "city_geo_puzzle:theme", theme },
          window.location.origin
        );
      }
    } catch (_) {}
  }

  function getOptionalGps(timeoutMs = 2500) {
    return new Promise((resolve) => {
      if (!navigator.geolocation) {
        resolve(null);
        return;
      }
      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        resolve(val);
      };
      const timer = setTimeout(() => finish(null), timeoutMs + 300);
      try {
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            clearTimeout(timer);
            if (pos && pos.coords) {
              finish({
                lat: pos.coords.latitude,
                lng: pos.coords.longitude,
                accuracy: pos.coords.accuracy,
              });
            } else {
              finish(null);
            }
          },
          () => {
            clearTimeout(timer);
            finish(null);
          },
          { enableHighAccuracy: true, timeout: timeoutMs, maximumAge: 30000 }
        );
      } catch (_) {
        clearTimeout(timer);
        finish(null);
      }
    });
  }

  const ADMIN_TOKEN_STORAGE_KEY = "city_geo_admin_token";
  function getAdminToken() {
    try {
      return (window.localStorage.getItem(ADMIN_TOKEN_STORAGE_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }
  function setAdminToken(token) {
    const clean = String(token || "").trim();
    try {
      if (clean) {
        window.localStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, clean);
      } else {
        window.localStorage.removeItem(ADMIN_TOKEN_STORAGE_KEY);
      }
    } catch (_) {
      // Ignore storage quota or private-mode errors
    }
    return clean;
  }
  function promptAdminToken(message) {
    const current = getAdminToken();
    const input = window.prompt(
      message || "请输入管理员令牌（CITY_GEO_ADMIN_TOKEN），留空并确认可清除已保存令牌：",
      current
    );
    if (input === null) return null;
    const saved = setAdminToken(input);
    showToast(saved ? "已保存管理员令牌" : "已清除管理员令牌");
    return saved;
  }
  async function adminFetch(url, options = {}) {
    const buildInit = (token) => {
      const headers = new Headers(options.headers || {});
      if (token && !headers.has("X-Admin-Token") && !headers.has("Authorization")) {
        headers.set("X-Admin-Token", token);
      }
      return { ...options, headers };
    };
    let resp = await fetch(url, buildInit(getAdminToken()));
    if (resp.status === 403) {
      const nextToken = promptAdminToken("该管理操作需要管理员令牌（CITY_GEO_ADMIN_TOKEN），请输入后重试：");
      if (nextToken) {
        resp = await fetch(url, buildInit(nextToken));
      }
    }
    return resp;
  }

  async function compressImageFile(file, { maxSide = 1600, maxBytes = 1500000, quality = 0.88 } = {}) {
    if (!file || !file.type || !file.type.startsWith("image/")) return file;
    if (file.size > 0 && file.size <= 350 * 1024 && /image\/(jpeg|png|webp)/i.test(file.type)) {
      return file;
    }
    const objUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = objUrl;
      });
      const srcW = img.naturalWidth || img.width;
      const srcH = img.naturalHeight || img.height;
      if (!srcW || !srcH) return file;
      const longest = Math.max(srcW, srcH);
      if (longest <= maxSide && file.size <= maxBytes) return file;

      const scale = longest > maxSide ? maxSide / longest : 1;
      const dstW = Math.max(1, Math.round(srcW * scale));
      const dstH = Math.max(1, Math.round(srcH * scale));
      const canvas = document.createElement("canvas");
      canvas.width = dstW;
      canvas.height = dstH;
      const ctx = canvas.getContext("2d");
      if (!ctx) return file;
      ctx.drawImage(img, 0, 0, dstW, dstH);

      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
      if (!blob || blob.size >= file.size) return file;
      const baseName = (file.name || "photo").replace(/\.[^.]+$/, "");
      return new File([blob], `${baseName}.jpg`, { type: "image/jpeg", lastModified: Date.now() });
    } catch (_) {
      return file;
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  }

  // -------------------- Multi-Layered Navigation Controller --------------------
  const tabBtns = [
    document.getElementById("tabBtnHome"),
    document.getElementById("tabBtnCampaign"),
    document.getElementById("tabBtnStudio"),
    document.getElementById("tabBtnArchive"),
  ];
  const tabPanes = {
    home: document.getElementById("paneHome"),
    campaign: document.getElementById("paneCampaign"),
    studio: document.getElementById("paneStudio"),
    archive: document.getElementById("paneArchive"),
  };

  function switchTab(tabName, { scrollTop = true } = {}) {
    const valid = tabPanes[tabName] ? tabName : "home";
    tabBtns.forEach(b => b.classList.toggle("active", b.dataset.tab === valid));
    Object.entries(tabPanes).forEach(([k, el]) => el.classList.toggle("active", k === valid));
    if (scrollTop) window.scrollTo({ top: 0, behavior: "smooth" });
  }
  tabBtns.forEach(btn => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  document.getElementById("brandHomeBtn").addEventListener("click", () => switchTab("home"));
  document.querySelectorAll("[data-goto-tab]").forEach(el => {
    el.addEventListener("click", () => switchTab(el.dataset.gotoTab));
  });

  // Studio 3-View Sub-View Switcher (compose vs. stage vs. builder)
  const studioComposeView = document.getElementById("studioComposeView");
  const studioStagePanel = document.getElementById("stagePanel");
  const studioRouteBuilder = document.getElementById("routeBuilderSection");
  const studioStepComposeBtn = document.getElementById("studioStepComposeBtn");
  const studioStepStageBtn = document.getElementById("studioStepStageBtn");
  const studioStepRouteBtn = document.getElementById("studioStepRouteBtn");
  const studioStageReadyDot = document.getElementById("studioStageReadyDot");

  function switchStudioView(viewName) {
    const target = (viewName === "stage" && Boolean(state.currentPuzzle))
      ? "stage"
      : (viewName === "builder" ? "builder" : "compose");
    if (studioComposeView) studioComposeView.classList.toggle("hidden", target !== "compose");
    if (studioStagePanel) studioStagePanel.classList.toggle("hidden", target !== "stage");
    if (studioRouteBuilder) studioRouteBuilder.classList.toggle("hidden", target !== "builder");
    if (studioStepComposeBtn) {
      studioStepComposeBtn.classList.toggle("active", target === "compose");
      studioStepComposeBtn.setAttribute("aria-selected", target === "compose" ? "true" : "false");
    }
    if (studioStepStageBtn) {
      studioStepStageBtn.classList.toggle("active", target === "stage");
      studioStepStageBtn.setAttribute("aria-selected", target === "stage" ? "true" : "false");
    }
    if (studioStepRouteBtn) {
      studioStepRouteBtn.classList.toggle("active", target === "builder");
      studioStepRouteBtn.setAttribute("aria-selected", target === "builder" ? "true" : "false");
    }
    if (target === "builder" && typeof rbRenderTopoPreview === "function") {
      rbRenderTopoPreview();
    }
    if (target === "stage" || target === "builder") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }
  studioStepComposeBtn.addEventListener("click", () => switchStudioView("compose"));
  studioStepStageBtn.addEventListener("click", () => switchStudioView("stage"));
  if (studioStepRouteBtn) studioStepRouteBtn.addEventListener("click", () => switchStudioView("builder"));
  document.getElementById("studioBackToComposeBtn").addEventListener("click", () => switchStudioView("compose"));
  document.getElementById("studioGoHistoryBtn").addEventListener("click", () => {
    switchArchiveView("history");
    switchTab("archive");
  });

  // Archive 2-Tab Sub-View Switcher (history vs. leaderboard)
  const archiveHistorySection = document.getElementById("archiveHistorySection");
  const archiveLbSection = document.getElementById("campLeaderboardSection");
  const archiveTabHistory = document.getElementById("archiveTabHistory");
  const archiveTabLeaderboard = document.getElementById("archiveTabLeaderboard");

  function switchArchiveView(viewName) {
    const isLb = viewName === "leaderboard";
    archiveHistorySection.classList.toggle("hidden", isLb);
    archiveLbSection.classList.toggle("hidden", !isLb);
    archiveTabHistory.classList.toggle("active", !isLb);
    archiveTabHistory.setAttribute("aria-selected", !isLb ? "true" : "false");
    archiveTabLeaderboard.classList.toggle("active", isLb);
    archiveTabLeaderboard.setAttribute("aria-selected", isLb ? "true" : "false");
    if (isLb) loadLeaderboard(campState.activeCampaignId);
  }
  archiveTabHistory.addEventListener("click", () => switchArchiveView("history"));
  archiveTabLeaderboard.addEventListener("click", () => switchArchiveView("leaderboard"));

  document.getElementById("campGoLeaderboardBtn").addEventListener("click", () => {
    switchArchiveView("leaderboard");
    switchTab("archive");
  });
  document.getElementById("certViewLbBtn").addEventListener("click", () => {
    switchArchiveView("leaderboard");
    switchTab("archive");
  });

  // -------------------- Studio Preset Deck Tabs --------------------
  const deckTabs = Array.from(document.querySelectorAll("[data-deck-target]"));
  const gsDeckEl = document.getElementById("photoNativeSection");
  const phDeckEl = document.getElementById("puzzleHuntSection");
  function switchPresetDeck(target) {
    deckTabs.forEach(t => {
      const active = t.dataset.deckTarget === target;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
    if (gsDeckEl) gsDeckEl.classList.toggle("deck-hidden", target !== "gs");
    if (phDeckEl) phDeckEl.classList.toggle("deck-hidden", target !== "ph");
  }
  deckTabs.forEach(t => t.addEventListener("click", () => switchPresetDeck(t.dataset.deckTarget)));

  // Home Resume Banner Elements
  const homeResumeBanner = document.getElementById("homeResumeBanner");
  const homeResumeTitle = document.getElementById("homeResumeTitle");
  const homeResumeSub = document.getElementById("homeResumeSub");
  const homeResumeBtn = document.getElementById("homeResumeBtn");
  const navCampaignLiveDot = document.getElementById("navCampaignLiveDot");
  homeResumeBtn.addEventListener("click", () => switchTab("campaign"));

  function updateHomeResumeBanner(sess) {
    if (!sess) {
      homeResumeBanner.classList.add("hidden");
      navCampaignLiveDot.classList.remove("visible");
      return;
    }
    navCampaignLiveDot.classList.add("visible");
    homeResumeBanner.classList.remove("hidden");
    const statusText = sess.completed
      ? "已完成全部关卡 · 查看通关证书"
      : (sess.current_stage_index >= sess.total_checkpoints
        ? "已集齐四枚残片 · 终极汇合关待解"
        : `第 ${sess.current_stage_index + 1}/${sess.total_checkpoints} 站 · 当前得分 ${sess.score} 分`);
    homeResumeTitle.textContent = `进行中的定向小队：${sess.team_name}`;
    homeResumeSub.textContent = `${sess.campaign_title || "城市几何定向"} · ${statusText}`;
  }

  // ==================== CAMPAIGN MODE LOGIC ====================
  const CAMP_STORAGE_KEY = "city_geo_puzzle_campaign_session_id";
  const campState = {
    campaigns: [],
    activeCampaignId: null,
    session: null,
    coopRole: null,
    timerInterval: null,
    stageHintsUsed: 0,
    metaHintsRevealed: 0,
    frameObserver: null,
    isBusy: false,
    sseSource: null,
    sseSessionId: null,
    sseRetryTimer: null,
    sseRetryDelayMs: 1500,
    gmMonitorOpen: false,
  };

  const cEls = {
    lobbySection: document.getElementById("campLobbySection"),
    routeTabs: document.getElementById("campRouteTabs"),
    campusPill: document.getElementById("campCampusPill"),
    statsPill: document.getElementById("campStatsPill"),
    heroTitle: document.getElementById("campHeroTitle"),
    heroSub: document.getElementById("campHeroSub"),
    heroStory: document.getElementById("campHeroStory"),
    routePreview: document.getElementById("campRoutePreview"),
    teamInput: document.getElementById("campTeamInput"),
    startBtn: document.getElementById("campStartBtn"),
    lobbyError: document.getElementById("campLobbyError"),
    dashboardSection: document.getElementById("campDashboardSection"),
    activeWorkspace: document.getElementById("campActiveWorkspace"),
    teamDisplay: document.getElementById("campTeamDisplay"),
    roleBadge: document.getElementById("campRoleBadge"),
    routeDisplay: document.getElementById("campRouteDisplay"),
    timerDisplay: document.getElementById("campTimerDisplay"),
    scoreDisplay: document.getElementById("campScoreDisplay"),
    copyTeamBBtn: document.getElementById("campCopyTeamBBtn"),
    newTeamBtn: document.getElementById("campNewTeamBtn"),
    nodeStepper: document.getElementById("campNodeStepper"),
    fragmentSlots: document.getElementById("campFragmentSlots"),
    missionSection: document.getElementById("campMissionSection"),
    directionBanner: document.getElementById("campDirectionBanner"),
    stageCodePill: document.getElementById("campStageCodePill"),
    stageModePill: document.getElementById("campStageModePill"),
    stageTitle: document.getElementById("campStageTitle"),
    stageLoc: document.getElementById("campStageLoc"),
    stageStory: document.getElementById("campStageStory"),
    stageNav: document.getElementById("campStageNav"),
    photoInput: document.getElementById("campPhotoInput"),
    checkinCameraBtn: document.getElementById("campCheckinCameraBtn"),
    checkinSampleBtn: document.getElementById("campCheckinSampleBtn"),
    lenientCheck: document.getElementById("campLenientCheck"),
    coopCheck: document.getElementById("campCoopCheck"),
    diagBanner: document.getElementById("campDiagBanner"),
    puzzleWrap: document.getElementById("campPuzzleWrap"),
    puzzleTitle: document.getElementById("campPuzzleTitle"),
    puzzleCipher: document.getElementById("campPuzzleCipher"),
    coopRoleABtn: document.getElementById("campCoopRoleABtn"),
    coopRoleBBtn: document.getElementById("campCoopRoleBBtn"),
    coopCopyBBtn: document.getElementById("campCoopCopyBBtn"),
    coopBar: document.getElementById("campCoopBar"),
    coopCopyABtn: document.getElementById("campCoopCopyABtn"),
    coopCopyBLinkBtn: document.getElementById("campCoopCopyBLinkBtn"),
    coopCopySingleBBtn: document.getElementById("campCoopCopySingleBBtn"),
    puzzleOpenBtn: document.getElementById("campPuzzleOpenBtn"),
    puzzleFrame: document.getElementById("campPuzzleFrame"),
    manualAnswerInput: document.getElementById("campManualAnswerInput"),
    manualSolveBtn: document.getElementById("campManualSolveBtn"),
    metaSection: document.getElementById("campMetaSection"),
    metaTitle: document.getElementById("campMetaTitle"),
    metaFrags: document.getElementById("campMetaFrags"),
    metaShellBox: document.getElementById("campMetaShellBox"),
    metaStory: document.getElementById("campMetaStory"),
    metaPrompt: document.getElementById("campMetaPrompt"),
    metaHintsBox: document.getElementById("campMetaHintsBox"),
    metaAnswerInput: document.getElementById("campMetaAnswerInput"),
    metaSubmitBtn: document.getElementById("campMetaSubmitBtn"),
    metaHintBtn: document.getElementById("campMetaHintBtn"),
    metaFeedback: document.getElementById("campMetaFeedback"),
    certSection: document.getElementById("campCertSection"),
    certTitle: document.getElementById("certTitle"),
    certTeamName: document.getElementById("certTeamName"),
    certQuote: document.getElementById("certQuote"),
    certStats: document.getElementById("certStats"),
    certFrags: document.getElementById("certFrags"),
    certTrophyWall: document.getElementById("certTrophyWall"),
    certRestartBtn: document.getElementById("certRestartBtn"),
    lbMeta: document.getElementById("campLbMeta"),
    lbBody: document.getElementById("campLbBody"),
    lbRefreshBtn: document.getElementById("campLbRefreshBtn"),
    joinCodeInput: document.getElementById("campJoinCodeInput"),
    joinNameInput: document.getElementById("campJoinNameInput"),
    joinBtn: document.getElementById("campJoinBtn"),
    squadBar: document.getElementById("campSquadBar"),
    joinCodePill: document.getElementById("campJoinCodePill"),
    copyInviteBtn: document.getElementById("campCopyInviteBtn"),
    sseStatusPill: document.getElementById("campSseStatusPill"),
    sseDot: document.getElementById("campSseDot"),
    sseStatusText: document.getElementById("campSseStatusText"),
    membersList: document.getElementById("campMembersList"),
    broadcastBanner: document.getElementById("campBroadcastBanner"),
    gmConsole: document.getElementById("campGmConsole"),
    broadcastInput: document.getElementById("campBroadcastInput"),
    broadcastBtn: document.getElementById("campBroadcastBtn"),
    adminTokenBtn: document.getElementById("campAdminTokenBtn"),
    skipStageBtn: document.getElementById("campSkipStageBtn"),
    gmToggleBtn: document.getElementById("campGmToggleBtn"),
    gmPanel: document.getElementById("campGmPanel"),
    gmMeta: document.getElementById("campGmMeta"),
    gmBody: document.getElementById("campGmBody"),
  };

  function formatDuration(totalSec) {
    const s = Math.max(0, Math.floor(Number(totalSec) || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function showCampDiag(el, text, ok) {
    if (!text) {
      el.classList.remove("visible", "ok", "fail");
      el.textContent = "";
      return;
    }
    el.textContent = text;
    el.classList.remove("ok", "fail");
    el.classList.add("visible", ok ? "ok" : "fail");
  }

  function syncCampIframeHeight() {
    try {
      const doc = cEls.puzzleFrame.contentDocument;
      if (!doc || !doc.body) return;
      const h = Math.max(doc.documentElement.scrollHeight, doc.body.scrollHeight, 660);
      cEls.puzzleFrame.style.height = `${h + 24}px`;
    } catch (_) {}
  }

  cEls.puzzleFrame.addEventListener("load", () => {
    syncIframeTheme(cEls.puzzleFrame, getCurrentTheme());
    syncCampIframeHeight();
    try {
      const doc = cEls.puzzleFrame.contentDocument;
      if (!doc || !doc.body) return;
      if (campState.frameObserver) campState.frameObserver.disconnect();
      const mo = new MutationObserver(() => syncCampIframeHeight());
      mo.observe(doc.body, { childList: true, subtree: true, attributes: true });
      campState.frameObserver = mo;
      doc.querySelectorAll("details").forEach(d => d.addEventListener("toggle", syncCampIframeHeight));
    } catch (_) {}
  });

  function updateCampTimer() {
    const sess = campState.session;
    if (!sess) return;
    let sec = Number(sess.elapsed_sec || 0);
    if (!sess.completed && sess.started_ts) {
      sec = Math.max(0, Date.now() / 1000 - Number(sess.started_ts));
    }
    const pen = Number(sess.time_penalty_sec || 0);
    cEls.timerDisplay.textContent = pen > 0 ? `${formatDuration(sec)} (+${pen}s)` : formatDuration(sec);
  }

  function startCampTimerLoop() {
    if (campState.timerInterval) clearInterval(campState.timerInterval);
    updateCampTimer();
    campState.timerInterval = setInterval(updateCampTimer, 1000);
  }

  function renderLobby(camp) {
    if (!camp) return;
    campState.activeCampaignId = camp.campaign_id;
    const homeCampMeta = document.getElementById("homeCampMeta");
    if (homeCampMeta) {
      homeCampMeta.textContent = `${camp.checkpoint_count || 4} 站实景 + 终极关 · 已完赛 ${camp.completed_teams || 0} 队`;
    }
    if (cEls.routeTabs) {
      if (campState.campaigns.length > 1) {
        cEls.routeTabs.classList.remove("hidden");
        cEls.routeTabs.innerHTML = "";
        campState.campaigns.forEach(c => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `btn-secondary btn-sm${c.campaign_id === camp.campaign_id ? " btn-brass-ghost" : ""}`;
          btn.textContent = c.title || c.campaign_id;
          btn.addEventListener("click", () => {
            renderLobby(c);
            loadLeaderboard(c.campaign_id);
          });
          cEls.routeTabs.appendChild(btn);
        });
      } else {
        cEls.routeTabs.classList.add("hidden");
      }
    }
    cEls.campusPill.textContent = camp.campus || "城市几何定向";
    cEls.statsPill.textContent = `${camp.checkpoint_count} 站 + 终极关 · 已完赛 ${camp.completed_teams || 0} 队`;
    cEls.heroTitle.textContent = camp.title || camp.campaign_id;
    cEls.heroSub.textContent = camp.subtitle || "";
    cEls.heroStory.textContent = camp.story_intro || "";

    cEls.routePreview.innerHTML = "";
    (camp.checkpoints || []).forEach((cp, i) => {
      const div = document.createElement("div");
      div.className = "route-stop";
      div.innerHTML = `
        <div class="route-dot">0${i + 1}</div>
        <div>
          <div class="route-stop-top">
            <span class="route-stop-name">${escapeHtml(cp.name)}</span>
            <span class="route-stop-mode">${escapeHtml(cp.expected_mode_label)}</span>
          </div>
          <div class="route-stop-loc">${escapeHtml(cp.code)} · ${escapeHtml(cp.location_name || "")}</div>
        </div>
      `;
      cEls.routePreview.appendChild(div);
    });
    const metaDiv = document.createElement("div");
    metaDiv.className = "route-stop meta";
    metaDiv.innerHTML = `
      <div class="route-dot">★</div>
      <div>
        <div class="route-stop-top">
          <span class="route-stop-name">${escapeHtml(camp.meta_title || "终极汇合关")}</span>
          <span class="route-stop-mode">终极星盘</span>
        </div>
        <div class="route-stop-loc">META · 集齐四枚残片解锁</div>
      </div>
    `;
    cEls.routePreview.appendChild(metaDiv);
  }

  function renderCampaignSession(sess) {
    campState.session = sess;
    updateHomeResumeBanner(sess);
    if (!sess) {
      disconnectCampaignSse();
      cEls.lobbySection.classList.remove("hidden");
      cEls.dashboardSection.classList.add("hidden");
      cEls.activeWorkspace.classList.add("hidden");
      cEls.missionSection.classList.add("hidden");
      cEls.metaSection.classList.add("hidden");
      cEls.certSection.classList.add("hidden");
      if (campState.timerInterval) clearInterval(campState.timerInterval);
      return;
    }

    campState.activeCampaignId = sess.campaign_id;
    cEls.lobbySection.classList.add("hidden");
    cEls.dashboardSection.classList.remove("hidden");
    cEls.activeWorkspace.classList.remove("hidden");
    cEls.teamDisplay.textContent = sess.team_name;
    const isOfficial = sess.session_mode === "official";
    const modeBadge = isOfficial ? "正式计分" : "演练模式";
    cEls.routeDisplay.textContent = `${sess.campaign_title} · [${modeBadge}] · ${sess.session_id}`;
    cEls.scoreDisplay.textContent = `${sess.score} 分`;
    if (cEls.checkinSampleBtn) {
      cEls.checkinSampleBtn.classList.toggle("hidden", isOfficial);
    }
    if (cEls.lenientCheck) {
      if (isOfficial) cEls.lenientCheck.checked = false;
      const lenientWrap = cEls.lenientCheck.closest("label");
      if (lenientWrap) lenientWrap.classList.toggle("hidden", isOfficial);
    }
    startCampTimerLoop();
    renderSquadSync(sess);
    renderBroadcastBanner(sess);
    connectCampaignSse(sess.session_id);

    cEls.nodeStepper.innerHTML = "";
    (sess.nodes || []).forEach((node, idx) => {
      const div = document.createElement("div");
      div.className = `step-node ${node.status}`;
      const iconText = node.status === "completed" ? "✓" : (node.code === "META" ? "★" : `0${idx + 1}`);
      div.innerHTML = `
        <div class="step-icon">${escapeHtml(iconText)}</div>
        <div class="step-meta">
          <div class="step-name" title="${escapeHtml(node.name)}">${escapeHtml(node.name)}</div>
          <div class="step-mode">${escapeHtml(node.expected_mode_label || node.expected_mode)}</div>
        </div>
      `;
      cEls.nodeStepper.appendChild(div);
    });

    cEls.fragmentSlots.innerHTML = "";
    (sess.fragments || []).forEach(slot => {
      const div = document.createElement("div");
      div.className = `frag-slot${slot.unlocked ? " unlocked" : ""}`;
      div.title = slot.unlocked ? `${slot.label}（${slot.checkpoint_name}）` : "尚未解锁";
      const isWord = slot.unlocked && String(slot.char || "").length > 1;
      div.innerHTML = `
        <div class="frag-char${isWord ? " is-word" : ""}">${slot.unlocked ? escapeHtml(slot.char) : "·"}</div>
        <div class="frag-sub">${slot.unlocked ? "已印录" : `0${slot.index + 1}`}</div>
      `;
      cEls.fragmentSlots.appendChild(div);
    });

    if (sess.completed && sess.certificate) {
      cEls.missionSection.classList.add("hidden");
      cEls.metaSection.classList.add("hidden");
      cEls.certSection.classList.remove("hidden");
      renderCertificate(sess.certificate);
      loadLeaderboard(sess.campaign_id);
      return;
    }

    cEls.certSection.classList.add("hidden");

    if (sess.meta_puzzle && sess.current_stage_index >= sess.total_checkpoints) {
      cEls.missionSection.classList.add("hidden");
      cEls.metaSection.classList.remove("hidden");
      renderMetaStage(sess);
      return;
    }

    cEls.metaSection.classList.add("hidden");
    cEls.missionSection.classList.remove("hidden");

    const cp = sess.current_checkpoint;
    if (!cp) return;
    campState.stageHintsUsed = Number(cp.hints_used || 0);

    if (sess.previous_direction_clue) {
      cEls.directionBanner.textContent = `上一站方位指引：${sess.previous_direction_clue}`;
      cEls.directionBanner.classList.remove("hidden");
    } else {
      cEls.directionBanner.classList.add("hidden");
    }

    cEls.stageCodePill.textContent = `${cp.code} · 第 ${cp.index + 1}/${sess.total_checkpoints} 站`;
    cEls.stageModePill.textContent = `目标几何：${cp.expected_mode_label}`;
    cEls.stageTitle.textContent = cp.name;
    cEls.stageLoc.textContent = cp.location_name || "";
    cEls.stageStory.textContent = cp.story_text || "";
    cEls.stageNav.textContent = `寻点诗笺：${cp.navigation_clue || ""}`;

    cEls.checkinSampleBtn.disabled = !cp.sample_path;

    if (cp.checked_in && cp.card_url) {
      cEls.puzzleWrap.classList.remove("hidden");
      cEls.puzzleTitle.textContent = cp.riddle_title || `${cp.name} · 专属实景谜题卡`;
      cEls.puzzleCipher.textContent = cp.cipher_display_name || cp.recommended_cipher || "";
      const hasCoop = Boolean(cp.role_a_card_url && cp.role_b_card_url);
      const defaultRole = campState.coopRole === "b" ? "b" : "a";
      const activeUrl = hasCoop ? (defaultRole === "b" ? cp.role_b_card_url : cp.role_a_card_url) : cp.card_url;
      cEls.puzzleOpenBtn.href = activeUrl;
      const copyTextWithToast = (relUrl, okMsg, promptLabel) => {
        const fullUrl = new URL(relUrl, window.location.origin).href;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(fullUrl).then(() => showToast(okMsg));
        } else {
          window.prompt(promptLabel, fullUrl);
        }
      };
      const setCampCoopRole = (role) => {
        const isB = role === "b";
        const targetUrl = isB ? cp.role_b_card_url : cp.role_a_card_url;
        cEls.puzzleFrame.setAttribute("data-card-url", targetUrl);
        cEls.puzzleFrame.src = targetUrl;
        cEls.puzzleOpenBtn.href = targetUrl;
        if (cEls.coopRoleABtn) cEls.coopRoleABtn.classList.toggle("btn-brass-ghost", !isB);
        if (cEls.coopRoleBBtn) cEls.coopRoleBBtn.classList.toggle("btn-brass-ghost", isB);
      };
      if (cEls.coopBar) cEls.coopBar.classList.toggle("hidden", !hasCoop);
      if (cEls.coopRoleABtn && cEls.coopRoleBBtn && cEls.coopCopyBBtn) {
        cEls.coopRoleABtn.classList.toggle("hidden", !hasCoop);
        cEls.coopRoleBBtn.classList.toggle("hidden", !hasCoop);
        cEls.coopCopyBBtn.classList.toggle("hidden", !hasCoop);
        if (hasCoop) {
          cEls.coopRoleABtn.classList.toggle("btn-brass-ghost", defaultRole !== "b");
          cEls.coopRoleBBtn.classList.toggle("btn-brass-ghost", defaultRole === "b");
          cEls.coopRoleABtn.onclick = () => setCampCoopRole("a");
          cEls.coopRoleBBtn.onclick = () => setCampCoopRole("b");
          cEls.coopCopyBBtn.onclick = () => copyTextWithToast(cp.role_b_card_url, "已复制队友 B 隔离链接，发给队友手机即可开玩！", "复制以下链接发给队友（档案员 B）：");
          if (cEls.coopCopyABtn) cEls.coopCopyABtn.onclick = () => copyTextWithToast(cp.role_a_card_url, "已复制观测员 A 隔离链接", "复制观测员 A 链接：");
          if (cEls.coopCopyBLinkBtn) cEls.coopCopyBLinkBtn.onclick = () => copyTextWithToast(cp.role_b_card_url, "已复制档案员 B 隔离链接", "复制档案员 B 链接：");
          if (cEls.coopCopySingleBBtn) {
            const singleB = (cp.coop_links && cp.coop_links.single_page_role_b_url) || `${cp.card_url}?role=b`;
            cEls.coopCopySingleBBtn.onclick = () => copyTextWithToast(singleB, "已复制单页 ?role=b 链接", "复制单页 ?role=b 链接：");
          }
        }
      }
      if (cEls.puzzleFrame.getAttribute("data-card-url") !== activeUrl) {
        cEls.puzzleFrame.setAttribute("data-card-url", activeUrl);
        cEls.puzzleFrame.src = activeUrl;
      }
      if (cp.verification && cp.verification.reason) {
        showCampDiag(cEls.diagBanner, cp.verification.reason, true);
      }
    } else {
      cEls.puzzleWrap.classList.add("hidden");
      cEls.puzzleFrame.removeAttribute("data-card-url");
      cEls.puzzleFrame.removeAttribute("src");
      showCampDiag(cEls.diagBanner, "", true);
    }
  }

  function renderMetaStage(sess) {
    const mp = sess.meta_puzzle;
    cEls.metaTitle.textContent = mp.title || "终极汇合关";
    cEls.metaStory.textContent = mp.story_text || "";
    cEls.metaPrompt.textContent = mp.riddle_prompt || "";
    const frags = sess.fragments || [];
    cEls.metaFrags.innerHTML = "";
    const fragChips = [];
    frags.forEach((f) => {
      const el = document.createElement("div");
      const txt = String(f.char || "");
      el.className = `meta-frag-big${txt.length > 1 ? " is-word" : ""}`;
      el.textContent = txt;
      cEls.metaFrags.appendChild(el);
      fragChips.push(el);
    });

    if (cEls.metaShellBox) {
      const shell = mp.meta_shell;
      if (shell && Array.isArray(shell.axes) && shell.axes.length) {
        const axes = shell.axes;
        let selectedFragIdx = -1;
        const placedFragIdx = axes.map(() => -1);
        const MERIDIAN_COL = 3;

        const syncFragChipStates = () => {
          fragChips.forEach((chip, idx) => {
            const isSelected = idx === selectedFragIdx;
            const isPlaced = placedFragIdx.includes(idx);
            chip.classList.toggle("is-selected", isSelected);
            chip.classList.toggle("is-placed", isPlaced && !isSelected);
            chip.title = isSelected
              ? "已选中：请点击下方对应几何轴线槽位放入"
              : "点击选中该 Feeder 密匙，再点击下方几何轴线对齐";
          });
        };

        const renderBlueprint = () => {
          const rowsHtml = axes.map((ax, rIdx) => {
            const fIdx = placedFragIdx[rIdx];
            const word = fIdx >= 0 && frags[fIdx] ? String(frags[fIdx].char || "") : "";
            const exIdx = Number(ax.extract_index || 1) - 1;
            const startCol = MERIDIAN_COL - exIdx;
            let cells = "";
            for (let col = 0; col < 7; col++) {
              const charIdx = col - startCol;
              const inWord = charIdx >= 0 && charIdx < Number(ax.length || 4);
              const isMer = col === MERIDIAN_COL;
              if (!inWord) {
                cells += '<div class="meta-shell-cell is-empty"></div>';
              } else {
                const ch = word[charIdx] || (isMer ? "✦" : "·");
                cells += `<div class="meta-shell-cell${isMer ? " is-meridian" : ""}">${escapeHtml(ch)}</div>`;
              }
            }
            const rowStateCls = word ? " is-filled" : (selectedFragIdx >= 0 ? " is-awaiting" : "");
            return `
              <div class="meta-shell-row is-clickable${rowStateCls}" data-row-idx="${rIdx}" title="${word ? "点击取出或替换为当前选中密匙" : "点击放入当前选中的 Feeder 密匙"}">
                <div class="meta-shell-axis"><strong>${escapeHtml(ax.icon || "✦")} ${escapeHtml(ax.label)}</strong><span>${escapeHtml(ax.clue || "")}</span></div>
                <div class="meta-shell-cells">${cells}</div>
              </div>
            `;
          }).join("");
          const placedCount = placedFragIdx.filter((idx) => idx >= 0).length;
          const selectedHint = selectedFragIdx >= 0 && frags[selectedFragIdx]
            ? `当前已选中「${escapeHtml(frags[selectedFragIdx].char || "")}」，请点击下方对应几何轴线放入`
            : "先点击上方一枚 Feeder 密匙，再点击下方对应的几何轴线完成对齐";
          cEls.metaShellBox.innerHTML = `
            <div class="meta-shell-box">
              <div class="meta-shell-head">
                <span class="meta-shell-title">${escapeHtml(shell.blueprint_title || "Shell Meta 子午蓝图")}</span>
                <div style="display:flex;gap:8px;">
                  <button type="button" class="btn-secondary btn-sm" id="metaShellClearBtn">重置蓝图</button>
                </div>
              </div>
              <p class="meta-shell-note">${escapeHtml(shell.mechanic_note || "")}</p>
              <div class="meta-shell-grid">${rowsHtml}</div>
              <div class="meta-shell-readout">
                <span>✦ 已对齐 <strong>${placedCount}/${axes.length}</strong> 条轴线 · 请沿金色子午线自上而下读出终极口令并输入下方提交</span>
                <span>${selectedHint}</span>
              </div>
            </div>
          `;
          const clrBtn = document.getElementById("metaShellClearBtn");
          if (clrBtn) {
            clrBtn.onclick = () => {
              selectedFragIdx = -1;
              for (let i = 0; i < placedFragIdx.length; i++) placedFragIdx[i] = -1;
              renderBlueprint();
            };
          }
          cEls.metaShellBox.querySelectorAll(".meta-shell-row[data-row-idx]").forEach((rowEl) => {
            rowEl.addEventListener("click", () => {
              const rIdx = Number(rowEl.dataset.rowIdx);
              if (selectedFragIdx >= 0) {
                // 若该密匙原本在其它行，先移出，确保每枚密匙唯一归位
                for (let i = 0; i < placedFragIdx.length; i++) {
                  if (placedFragIdx[i] === selectedFragIdx) placedFragIdx[i] = -1;
                }
                placedFragIdx[rIdx] = selectedFragIdx;
                selectedFragIdx = -1;
                renderBlueprint();
              } else if (placedFragIdx[rIdx] >= 0) {
                placedFragIdx[rIdx] = -1;
                renderBlueprint();
              } else {
                showToast("请先点击上方一枚 Feeder 密匙，再点击此处放入");
              }
            });
          });
          syncFragChipStates();
        };

        fragChips.forEach((chip, i) => {
          chip.onclick = () => {
            selectedFragIdx = selectedFragIdx === i ? -1 : i;
            renderBlueprint();
          };
        });
        renderBlueprint();
      } else {
        cEls.metaShellBox.innerHTML = "";
      }
    }
    renderMetaHints(mp);
  }

  function renderMetaHints(metaOrHints) {
    cEls.metaHintsBox.innerHTML = "";
    const isArr = Array.isArray(metaOrHints);
    const hints = isArr ? metaOrHints : (metaOrHints && Array.isArray(metaOrHints.hints) ? metaOrHints.hints : []);
    const totalHints = isArr ? hints.length : Math.max(hints.length, Number((metaOrHints && metaOrHints.total_hints) || 0));
    const serverUsed = isArr ? campState.metaHintsRevealed : Math.max(hints.length, Number((metaOrHints && metaOrHints.hints_used) || 0));
    campState.metaHintsRevealed = Math.max(campState.metaHintsRevealed, serverUsed);
    for (let i = 0; i < hints.length; i++) {
      const div = document.createElement("div");
      div.className = "meta-hint-item";
      div.textContent = `提示 ${i + 1}：${hints[i]}`;
      cEls.metaHintsBox.appendChild(div);
    }
    cEls.metaHintBtn.disabled = totalHints === 0 || hints.length >= totalHints;
    cEls.metaHintBtn.textContent = hints.length >= totalHints
      ? "提示已全部展开"
      : `查看第 ${hints.length + 1} 阶提示（-25分）`;
  }

  function renderCertificate(cert) {
    cEls.certTitle.textContent = cert.title;
    cEls.certTeamName.textContent = `授予队伍 · ${cert.team_name}`;
    cEls.certQuote.textContent = `“${cert.quote}”`;
    cEls.certStats.innerHTML = `
      <span class="tag tag-brass">最终得分 ${cert.score} 分</span>
      <span class="tag">总耗时 ${formatDuration(cert.elapsed_sec)}</span>
      <span class="tag">有效成绩 ${formatDuration(cert.effective_elapsed_sec)}</span>
      <span class="tag tag-emerald">提示使用 ${cert.total_hints_used} 次</span>
    `;
    cEls.certFrags.innerHTML = "";
    (cert.fragments || []).forEach(ch => {
      const el = document.createElement("div");
      const txt = String(ch || "");
      el.className = `meta-frag-big${txt.length > 1 ? " is-word" : ""}`;
      if (txt.length <= 1) {
        el.style.width = "56px";
        el.style.height = "56px";
        el.style.fontSize = "24px";
      }
      el.textContent = txt;
      cEls.certFrags.appendChild(el);
    });
    cEls.certTrophyWall.innerHTML = "";
    (cert.trophy_wall || []).forEach(item => {
      const card = document.createElement("div");
      card.className = "trophy-item";
      card.innerHTML = `
        ${item.photo_url ? `<img src="${escapeHtml(item.photo_url)}" alt="${escapeHtml(item.name)}" />` : ""}
        <div class="trophy-cap">
          <div><strong>[${escapeHtml(item.fragment_char)}] ${escapeHtml(item.name)}</strong></div>
          <div style="color:var(--muted);font-size:11px;">${escapeHtml(item.expected_mode_label)} · +${Number(item.score_earned || 0)}分</div>
        </div>
      `;
      cEls.certTrophyWall.appendChild(card);
    });
    if (campState.session && campState.session.session_id && typeof loadSessionReplay === "function") {
      loadSessionReplay(campState.session.session_id);
    }
  }

  async function loadLeaderboard(campaignId) {
    const cid = campaignId || campState.activeCampaignId;
    if (!cid) return;
    const activeMode = campState.session && campState.session.session_mode === "official" ? "official" : "all";
    try {
      const resp = await fetch(`/api/campaigns/${encodeURIComponent(cid)}/leaderboard?mode=${encodeURIComponent(activeMode)}`);
      const data = await resp.json();
      const totalDone = data.total_completed || 0;
      const modeNote = activeMode === "official" ? "（正式计分榜）" : "（全部模式）";
      cEls.lbMeta.textContent = `已完赛 ${totalDone} 队 · 进行中 ${data.active_teams || 0} 队 ${modeNote}`;
      const lbBadge = document.getElementById("archiveLbBadge");
      if (lbBadge) lbBadge.textContent = String(totalDone);
      const hmTeams = document.getElementById("homeMetricTeams");
      if (hmTeams) hmTeams.textContent = `${totalDone} 队`;

      const entries = data.entries || [];
      if (!entries.length) {
        cEls.lbBody.innerHTML = '<div class="empty-state">暂无完赛队伍，前往「定向闯关」启程成为第一支登顶的探秘队。</div>';
        return;
      }
      const mySid = campState.session ? campState.session.session_id : "";
      const rows = entries.map(e => {
        const rankCls = e.rank <= 3 ? ` rank-${e.rank}` : "";
        const modeTag = e.session_mode === "official" ? '<span class="tag tag-emerald" style="margin-left:6px;font-size:10px;">正式</span>' : '<span class="tag" style="margin-left:6px;font-size:10px;">演练</span>';
        return `
        <tr class="${e.session_id === mySid ? "me" : ""}">
          <td class="lb-rank"><span class="lb-rank-badge${rankCls}">#${Number(e.rank || 0)}</span></td>
          <td><strong>${escapeHtml(e.team_name)}</strong>${modeTag}</td>
          <td style="color:var(--brass-bright);font-family:var(--mono);font-weight:700;">${Number(e.score || 0)}</td>
          <td style="font-family:var(--mono);font-variant-numeric:tabular-nums;">${formatDuration(e.effective_elapsed_sec)}</td>
          <td style="font-family:var(--mono);color:var(--muted);">${Number(e.total_hints_used || 0)} 次</td>
        </tr>
      `;
      }).join("");
      cEls.lbBody.innerHTML = `
        <table class="lb-table">
          <thead>
            <tr><th>排名</th><th>队名</th><th>综合得分</th><th>有效耗时</th><th>提示次数</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    } catch (_) {
      cEls.lbBody.innerHTML = '<div class="empty-state">排行榜加载失败。</div>';
    }
  }

  async function performCampaignCheckin({ file = null, samplePath = null }) {
    if (!campState.session || campState.isBusy) return;
    campState.isBusy = true;
    cEls.checkinCameraBtn.disabled = true;
    cEls.checkinSampleBtn.disabled = true;
    showCampDiag(cEls.diagBanner, "正在优化现场照片并执行几何特征比对，请稍候...", true);

    const fd = new FormData();
    if (file) {
      const [preparedFile, gps] = await Promise.all([
        compressImageFile(file),
        getOptionalGps(2500),
      ]);
      fd.append("file", preparedFile, preparedFile.name);
      if (gps && Number.isFinite(gps.lat) && Number.isFinite(gps.lng)) {
        fd.append("user_lat", String(gps.lat));
        fd.append("user_lng", String(gps.lng));
        if (Number.isFinite(gps.accuracy)) {
          fd.append("gps_accuracy_m", String(gps.accuracy));
        }
      }
    } else if (samplePath) {
      fd.append("sample_path", samplePath);
    }
    fd.append("lenient", cEls.lenientCheck.checked ? "true" : "false");
    if (cEls.coopCheck && cEls.coopCheck.checked) {
      fd.append("cipher", "asymmetric_coop");
    }

    try {
      const resp = await fetch(`/api/campaigns/session/${encodeURIComponent(campState.session.session_id)}/checkin`, {
        method: "POST",
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `视觉打卡失败 (HTTP ${resp.status})`);
      }
      if (!data.passed) {
        showCampDiag(cEls.diagBanner, data.reason || "视觉打卡未通过，请重新拍摄。", false);
      } else {
        showToast("几何特征匹配通过，专属实景谜题卡已展开");
        renderCampaignSession(data.session);
        cEls.puzzleWrap.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (err) {
      showCampDiag(cEls.diagBanner, err.message || "视觉打卡请求异常。", false);
    } finally {
      campState.isBusy = false;
      cEls.checkinCameraBtn.disabled = false;
      cEls.checkinSampleBtn.disabled = !(campState.session && campState.session.current_checkpoint && campState.session.current_checkpoint.sample_path);
    }
  }

  async function submitCampaignSolve(answer, { stage = "auto", hintsUsed = 0 } = {}) {
    if (!campState.session || campState.isBusy) return;
    const cleaned = String(answer || "").trim();
    if (!cleaned) return;
    campState.isBusy = true;
    try {
      const resp = await fetch(`/api/campaigns/session/${encodeURIComponent(campState.session.session_id)}/solve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answer: cleaned, hints_used: hintsUsed, stage }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `提交验证失败 (HTTP ${resp.status})`);
      }
      if (!data.passed) {
        if (stage === "meta") {
          showCampDiag(cEls.metaFeedback, data.message || "终极口令不正确。", false);
        } else {
          showCampDiag(cEls.diagBanner, data.message || "答案不正确，请重试。", false);
        }
        return;
      }
      cEls.manualAnswerInput.value = "";
      cEls.metaAnswerInput.value = "";
      showToast(data.message || "解密成功");
      renderCampaignSession(data.session);
      loadLeaderboard(data.session.campaign_id);
      if (data.completed) {
        cEls.certSection.scrollIntoView({ behavior: "smooth", block: "start" });
      } else {
        cEls.dashboardSection.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (err) {
      showToast(err.message || "提交验证出错");
    } finally {
      campState.isBusy = false;
    }
  }

  window.addEventListener("message", (ev) => {
    if (ev.origin !== window.location.origin) return;
    if (cEls.puzzleFrame && cEls.puzzleFrame.contentWindow && ev.source !== cEls.puzzleFrame.contentWindow) return;
    const msg = ev.data;
    if (!msg || typeof msg !== "object" || !campState.session || campState.session.completed) return;
    const cp = campState.session.current_checkpoint;
    if (!cp || !cp.puzzle_id || msg.puzzle_id !== cp.puzzle_id) return;

    if (msg.type === "city_geo_puzzle:hint") {
      campState.stageHintsUsed = Math.max(campState.stageHintsUsed, Number(msg.hints_used || 0));
      if (campState.session && campState.session.session_id) {
        fetch(`/api/campaigns/session/${encodeURIComponent(campState.session.session_id)}/hint`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stage: "checkpoint", count: campState.stageHintsUsed })
        }).catch(() => {});
      }
    } else if (msg.type === "city_geo_puzzle:solved" && msg.answer) {
      const hints = Math.max(campState.stageHintsUsed, Number(msg.hints_used || 0));
      submitCampaignSolve(msg.answer, { stage: "checkpoint", hintsUsed: hints });
    }
  });

  cEls.startBtn.addEventListener("click", async () => {
    const teamName = cEls.teamInput.value.trim();
    if (!teamName) {
      cEls.lobbyError.textContent = "请先输入参赛队名。";
      cEls.lobbyError.classList.add("visible");
      return;
    }
    cEls.lobbyError.classList.remove("visible");
    const cid = campState.activeCampaignId || "sjtu_geometry_hunt";
    const modeSel = document.getElementById("campModeSelect");
    const sessionMode = modeSel && modeSel.value === "official" ? "official" : "practice";
    cEls.startBtn.disabled = true;
    try {
      const resp = await fetch(`/api/campaigns/${encodeURIComponent(cid)}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ team_name: teamName, session_mode: sessionMode }),
      });
      const sess = await resp.json();
      if (!resp.ok) throw new Error(sess.detail || "建队失败");
      localStorage.setItem(CAMP_STORAGE_KEY, sess.session_id);
      campState.metaHintsRevealed = 0;
      renderCampaignSession(sess);
      loadLeaderboard(cid);
      showToast(`欢迎「${sess.team_name}」，定向闯关已开始计时`);
    } catch (err) {
      cEls.lobbyError.textContent = err.message || "无法创建定向闯关队伍。";
      cEls.lobbyError.classList.add("visible");
    } finally {
      cEls.startBtn.disabled = false;
    }
  });

  cEls.teamInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") cEls.startBtn.click();
  });

  function setSseIndicator(status, text) {
    if (!cEls.sseDot || !cEls.sseStatusText) return;
    cEls.sseDot.className = "sse-dot" + (status ? " " + status : "");
    cEls.sseStatusText.textContent = text;
  }

  function disconnectCampaignSse() {
    if (campState.sseRetryTimer) {
      clearTimeout(campState.sseRetryTimer);
      campState.sseRetryTimer = null;
    }
    if (campState.sseSource) {
      try { campState.sseSource.close(); } catch (_) {}
      campState.sseSource = null;
    }
    campState.sseSessionId = null;
    campState.sseRetryDelayMs = 1500;
    setSseIndicator("", "未连接");
  }

  function renderSquadSync(sess) {
    if (!sess) return;
    if (cEls.joinCodePill) {
      cEls.joinCodePill.textContent = `邀请码 ${sess.join_code || "------"}`;
    }
    if (cEls.membersList) {
      const members = Array.isArray(sess.members) ? sess.members : [];
      cEls.membersList.innerHTML = "";
      members.forEach((m) => {
        const span = document.createElement("span");
        span.className = "member-pill";
        const roleTag = m.role === "captain" ? "领队 · " : "";
        span.textContent = `${roleTag}${m.name || "队员"}`;
        cEls.membersList.appendChild(span);
      });
    }
    if (campState.sseSource && campState.sseSource.readyState === 1) {
      const online = Math.max(1, Number(sess.online_subscribers) || 1);
      setSseIndicator("live", `实时同步 · ${online} 台在线`);
    }
  }

  function renderBroadcastBanner(sess) {
    if (!cEls.broadcastBanner) return;
    const latest = sess && sess.latest_dispatch;
    if (!latest || !latest.message) {
      cEls.broadcastBanner.classList.add("hidden");
      cEls.broadcastBanner.innerHTML = "";
      return;
    }
    const rawTs = latest.sent_at || latest.created_at;
    const ts = rawTs ? new Date(rawTs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
    cEls.broadcastBanner.innerHTML = `
      <div class="broadcast-dispatch-head">
        <span>📡 ${escapeHtml(latest.sender || "领队")} · 全队指令</span>
        <span class="broadcast-dispatch-meta">${escapeHtml(ts)}</span>
      </div>
      <div class="broadcast-dispatch-body"></div>
    `;
    cEls.broadcastBanner.querySelector(".broadcast-dispatch-body").textContent = latest.message;
    cEls.broadcastBanner.classList.remove("hidden");
  }

  function connectCampaignSse(sessionId, { force = false } = {}) {
    if (!sessionId || typeof EventSource === "undefined") return;
    if (!force && campState.sseSource && campState.sseSessionId === sessionId) return;
    if (campState.sseRetryTimer) {
      clearTimeout(campState.sseRetryTimer);
      campState.sseRetryTimer = null;
    }
    if (campState.sseSource) {
      try { campState.sseSource.close(); } catch (_) {}
      campState.sseSource = null;
    }
    if (campState.sseSessionId !== sessionId) {
      campState.sseRetryDelayMs = 1500;
    }
    campState.sseSessionId = sessionId;
    if (navigator.onLine === false) {
      setSseIndicator("reconnecting", "离线待重连");
      return;
    }
    setSseIndicator("reconnecting", "同步连接中…");
    const es = new EventSource(`/api/campaigns/session/${encodeURIComponent(sessionId)}/events`);
    campState.sseSource = es;

    const handleSyncEvent = (ev) => {
      try {
        const evtType = ev.type || "message";
        const payload = JSON.parse(ev.data || "{}");
        if (payload.session) {
          renderCampaignSession(payload.session);
        }
        const stageNum = payload.stage_index !== undefined ? Number(payload.stage_index) + 1 : "";
        if (evtType === "connected") {
          campState.sseRetryDelayMs = 1500;
          const online = Math.max(1, Number(payload.session && payload.session.online_subscribers) || 1);
          setSseIndicator("live", `实时同步 · ${online} 台在线`);
        } else if (evtType === "member_joined") {
          const joinedName = payload.member_name || (payload.member && payload.member.name) || "新队友";
          showToast(`👥 队友「${joinedName}」已加入小队`);
        } else if (evtType === "checkin_passed") {
          showToast(`📍 队友已完成第 ${stageNum} 站打卡，谜题已同步解锁`);
        } else if (evtType === "stage_solved") {
          showToast(`🔓 队友已攻克第 ${stageNum} 站，进度已同步`);
          loadLeaderboard(campState.activeCampaignId);
        } else if (evtType === "stage_skipped") {
          showToast(`⏭️ 领队已应急放行第 ${stageNum} 站`);
          loadLeaderboard(campState.activeCampaignId);
        } else if (evtType === "gm_broadcast" && payload.dispatch) {
          showToast(`📡 ${payload.dispatch.sender || "领队"}：${payload.dispatch.message}`);
        } else if (evtType === "campaign_completed") {
          showToast("🏆 队伍已完成全部定向站点，荣耀证书已生成！");
          loadLeaderboard(campState.activeCampaignId);
        }
      } catch (_) {}
    };

    ["connected", "member_joined", "checkin_passed", "stage_solved", "stage_skipped", "gm_broadcast", "campaign_completed"].forEach((evtName) => {
      es.addEventListener(evtName, handleSyncEvent);
    });
    es.onopen = () => {
      campState.sseRetryDelayMs = 1500;
      const online = Math.max(1, Number(campState.session && campState.session.online_subscribers) || 1);
      setSseIndicator("live", `实时同步 · ${online} 台在线`);
    };
    es.onerror = () => {
      if (campState.sseSource !== es) return;
      try { es.close(); } catch (_) {}
      campState.sseSource = null;
      if (campState.sseSessionId !== sessionId) return;
      if (navigator.onLine === false) {
        setSseIndicator("reconnecting", "离线待重连");
        return;
      }
      const delay = campState.sseRetryDelayMs;
      campState.sseRetryDelayMs = Math.min(20000, Math.round(delay * 1.8));
      setSseIndicator("reconnecting", `重连中 (${Math.ceil(delay / 1000)}s)…`);
      campState.sseRetryTimer = setTimeout(() => {
        campState.sseRetryTimer = null;
        if (campState.sseSessionId === sessionId && document.visibilityState !== "hidden") {
          connectCampaignSse(sessionId, { force: true });
        }
      }, delay);
    };
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && campState.sseSessionId && !campState.sseSource && navigator.onLine !== false) {
      campState.sseRetryDelayMs = 1500;
      connectCampaignSse(campState.sseSessionId, { force: true });
    }
  });

  async function performJoinByCode(codeOverride, nameOverride) {
    const rawCode = (codeOverride !== undefined ? codeOverride : (cEls.joinCodeInput ? cEls.joinCodeInput.value : "")).trim().toUpperCase();
    const memberName = (nameOverride !== undefined ? nameOverride : (cEls.joinNameInput ? cEls.joinNameInput.value : "")).trim();
    if (!rawCode) {
      if (cEls.lobbyError) {
        cEls.lobbyError.textContent = "请输入 6 位队伍邀请码";
        cEls.lobbyError.classList.add("visible");
      }
      return;
    }
    if (cEls.lobbyError) cEls.lobbyError.classList.remove("visible");
    if (cEls.joinBtn) cEls.joinBtn.disabled = true;
    try {
      const resp = await fetch("/api/campaigns/join", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ join_code: rawCode, member_name: memberName || "队友" }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "加入队伍失败");
      const sess = data.session || data;
      localStorage.setItem(CAMP_STORAGE_KEY, sess.session_id);
      renderCampaignSession(sess);
      loadLeaderboard(sess.campaign_id);
      showToast(`已加入「${sess.team_name}」，全队进度将实时同步`);
    } catch (err) {
      if (cEls.lobbyError) {
        cEls.lobbyError.textContent = err.message || "加入队伍失败，请核对邀请码";
        cEls.lobbyError.classList.add("visible");
      }
    } finally {
      if (cEls.joinBtn) cEls.joinBtn.disabled = false;
    }
  }

  async function sendTeamBroadcast(sessionId, message, sender) {
    const msg = (message || "").trim();
    if (!sessionId || !msg) return;
    const resp = await adminFetch(`/api/campaigns/session/${encodeURIComponent(sessionId)}/broadcast`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sender: sender || "领队", message: msg }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "广播发送失败");
    if (data.session && campState.session && campState.session.session_id === sessionId) {
      renderCampaignSession(data.session);
    }
    showToast("已向全队终端推送实时广播");
  }

  async function performSkipStage(sessionId, reason) {
    if (!sessionId) return;
    const resp = await adminFetch(`/api/campaigns/session/${encodeURIComponent(sessionId)}/skip-stage`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason: reason || "领队应急放行" }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "应急放行失败");
    if (data.session && campState.session && campState.session.session_id === sessionId) {
      renderCampaignSession(data.session);
    }
    loadLeaderboard(campState.activeCampaignId);
    if (campState.gmMonitorOpen) loadGmSessionsOverview();
    showToast("已放行当前站点，残片已自动收录");
  }

  async function loadGmSessionsOverview() {
    const cid = campState.activeCampaignId;
    if (!cid || !cEls.gmBody) return;
    cEls.gmBody.innerHTML = `<div class="section-meta">正在读取全队实时态势…</div>`;
    try {
      const resp = await adminFetch(`/api/campaigns/${encodeURIComponent(cid)}/sessions`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "需要组织者口令才能查看全队态势");
      const list = data.sessions || [];
      if (cEls.gmMeta) cEls.gmMeta.textContent = `共 ${list.length} 支队伍 · 支持单队定向广播或应急放行`;
      if (!list.length) {
        cEls.gmBody.innerHTML = `<div class="section-meta">当前路线暂无进行中或已完赛队伍</div>`;
        return;
      }
      const rows = list.map((item) => {
        const onlineCls = (item.online_subscribers || 0) > 0 ? "online" : "";
        const statusLabel = item.stage_label || (item.completed ? "已通关" : `第 ${Number(item.current_stage_index || 0) + 1} 站`);
        const memberCnt = item.member_count || 1;
        return `
          <tr>
            <td><span class="gm-status-dot ${onlineCls}"></span><strong>${escapeHtml(item.team_name)}</strong><div class="section-meta" style="font-family:var(--font-mono);">${escapeHtml(item.join_code || "-")} · ${Number(memberCnt)}人</div></td>
            <td>${escapeHtml(statusLabel)}</td>
            <td style="font-family:var(--font-mono);">${Number(item.score || 0)} 分</td>
            <td style="font-family:var(--font-mono);">${Number(item.online_subscribers || 0)} 在线</td>
            <td>
              <div class="gm-row-actions">
                <button type="button" class="btn-secondary btn-sm gm-row-broadcast" data-sid="${escapeHtml(item.session_id)}" data-team="${escapeHtml(item.team_name)}">广播</button>
                ${item.completed ? "" : `<button type="button" class="btn-secondary btn-sm gm-row-skip" data-sid="${escapeHtml(item.session_id)}" data-team="${escapeHtml(item.team_name)}">放行</button>`}
              </div>
            </td>
          </tr>
        `;
      }).join("");
      cEls.gmBody.innerHTML = `<table class="lb-table gm-table"><thead><tr><th>队伍 / 邀请码</th><th>进度</th><th>得分</th><th>终端</th><th>调度</th></tr></thead><tbody>${rows}</tbody></table>`;
      cEls.gmBody.querySelectorAll(".gm-row-broadcast").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const msg = window.prompt(`向「${btn.dataset.team}」发送实时广播指令：`, "请各队员注意集合时间");
          if (!msg || !msg.trim()) return;
          try { await sendTeamBroadcast(btn.dataset.sid, msg.trim(), "房主调度"); } catch (e) { showToast(e.message); }
        });
      });
      cEls.gmBody.querySelectorAll(".gm-row-skip").forEach((btn) => {
        btn.addEventListener("click", async () => {
          if (!window.confirm(`确认应急放行「${btn.dataset.team}」的当前站点？（该站计 0 分并保留残片）`)) return;
          try { await performSkipStage(btn.dataset.sid, "房主全局应急放行"); } catch (e) { showToast(e.message); }
        });
      });
    } catch (err) {
      cEls.gmBody.innerHTML = `<div class="section-meta">加载全队监控失败</div>`;
    }
  }

  function resetToLobby() {
    disconnectCampaignSse();
    localStorage.removeItem(CAMP_STORAGE_KEY);
    campState.metaHintsRevealed = 0;
    try {
      const url = new URL(window.location.href);
      url.searchParams.delete("session");
      url.searchParams.delete("join");
      url.searchParams.delete("role");
      window.history.replaceState({}, "", url.pathname + (url.search || ""));
    } catch (_) {}
    renderCampaignSession(null);
    loadLeaderboard(campState.activeCampaignId);
  }
  cEls.newTeamBtn.addEventListener("click", resetToLobby);
  cEls.certRestartBtn.addEventListener("click", resetToLobby);
  cEls.lbRefreshBtn.addEventListener("click", () => {
    loadLeaderboard(campState.activeCampaignId);
    if (campState.gmMonitorOpen) loadGmSessionsOverview();
  });
  if (cEls.joinBtn) {
    cEls.joinBtn.addEventListener("click", () => performJoinByCode());
  }
  if (cEls.joinCodeInput) {
    cEls.joinCodeInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") performJoinByCode();
    });
  }
  if (cEls.copyInviteBtn) {
    cEls.copyInviteBtn.addEventListener("click", () => {
      if (!campState.session || !campState.session.join_code) return;
      const rel = (campState.session.team_join_urls && campState.session.team_join_urls.invite)
        || `/?tab=campaign&join=${encodeURIComponent(campState.session.join_code)}`;
      const fullUrl = new URL(rel, window.location.origin).href;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(fullUrl).then(() => showToast(`已复制邀请链接（邀请码 ${campState.session.join_code}）`));
      } else {
        window.prompt("复制以下邀请链接发给队友：", fullUrl);
      }
    });
  }
  if (cEls.broadcastBtn) {
    cEls.broadcastBtn.addEventListener("click", async () => {
      if (!campState.session || !cEls.broadcastInput) return;
      const text = cEls.broadcastInput.value.trim();
      if (!text) return;
      try {
        await sendTeamBroadcast(campState.session.session_id, text, "领队");
        cEls.broadcastInput.value = "";
      } catch (err) {
        showToast(err.message || "广播发送失败");
      }
    });
  }
  if (cEls.broadcastInput) {
    cEls.broadcastInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && cEls.broadcastBtn) cEls.broadcastBtn.click();
    });
  }
  if (cEls.adminTokenBtn) {
    cEls.adminTokenBtn.addEventListener("click", () => {
      promptAdminToken();
    });
  }
  if (cEls.skipStageBtn) {
    cEls.skipStageBtn.addEventListener("click", async () => {
      if (!campState.session) return;
      if (!window.confirm("确认应急放行当前站点？本站点将计 0 分，但自动收录对应残片并推进至下一站。")) return;
      try {
        await performSkipStage(campState.session.session_id, "领队应急放行");
      } catch (err) {
        showToast(err.message || "应急放行失败");
      }
    });
  }
  if (cEls.gmToggleBtn && cEls.gmPanel) {
    cEls.gmToggleBtn.addEventListener("click", () => {
      campState.gmMonitorOpen = !campState.gmMonitorOpen;
      cEls.gmPanel.classList.toggle("hidden", !campState.gmMonitorOpen);
      if (campState.gmMonitorOpen) loadGmSessionsOverview();
    });
  }

  cEls.checkinCameraBtn.addEventListener("click", () => {
    cEls.photoInput.value = "";
    cEls.photoInput.click();
  });
  cEls.photoInput.addEventListener("change", () => {
    if (cEls.photoInput.files && cEls.photoInput.files[0]) {
      performCampaignCheckin({ file: cEls.photoInput.files[0] });
    }
  });
  cEls.checkinSampleBtn.addEventListener("click", () => {
    const cp = campState.session && campState.session.current_checkpoint;
    if (cp && cp.sample_path) {
      performCampaignCheckin({ samplePath: cp.sample_path });
    }
  });
  cEls.manualSolveBtn.addEventListener("click", () => {
    submitCampaignSolve(cEls.manualAnswerInput.value, { stage: "checkpoint", hintsUsed: campState.stageHintsUsed });
  });
  cEls.manualAnswerInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") cEls.manualSolveBtn.click();
  });

  cEls.metaHintBtn.addEventListener("click", async () => {
    if (!campState.session || !campState.session.session_id || !campState.session.meta_puzzle) return;
    cEls.metaHintBtn.disabled = true;
    try {
      const resp = await fetch(`/api/campaigns/session/${encodeURIComponent(campState.session.session_id)}/hint`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage: "meta" })
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "获取提示失败");
      if (data.session) {
        campState.session = data.session;
        renderMetaHints(data.session.meta_puzzle || {});
      }
    } catch (err) {
      showToast(err.message || "获取提示失败");
      renderMetaHints(campState.session.meta_puzzle || {});
    }
  });
  cEls.metaSubmitBtn.addEventListener("click", () => {
    submitCampaignSolve(cEls.metaAnswerInput.value, { stage: "meta", hintsUsed: campState.metaHintsRevealed });
  });
  cEls.metaAnswerInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") cEls.metaSubmitBtn.click();
  });

  if (cEls.copyTeamBBtn) {
    cEls.copyTeamBBtn.addEventListener("click", () => {
      if (!campState.session || !campState.session.session_id) return;
      const rel = (campState.session.team_join_urls && campState.session.team_join_urls.role_b)
        || `/?tab=campaign&session=${encodeURIComponent(campState.session.session_id)}&role=b`;
      const fullUrl = new URL(rel, window.location.origin).href;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(fullUrl).then(() => showToast("已复制队友 B 入队分屏链接，发给队友手机即可同队不同屏！"));
      } else {
        window.prompt("复制以下链接发给队友（档案员 B）：", fullUrl);
      }
    });
  }

  async function bootstrapCampaign() {
    try {
      const qs = new URLSearchParams(window.location.search || "");
      const urlTab = (qs.get("tab") || "").toLowerCase();
      const urlSession = (qs.get("session") || "").trim();
      const urlJoin = (qs.get("join") || "").trim().toUpperCase();
      const urlRole = (qs.get("role") || "").toLowerCase();
      if (urlRole === "a" || urlRole === "b") {
        campState.coopRole = urlRole;
        if (cEls.roleBadge) {
          cEls.roleBadge.textContent = urlRole === "b" ? "🔒 档案员 B 视角" : "👁️ 观测员 A 视角";
          cEls.roleBadge.classList.remove("hidden");
        }
      }
      if (urlTab === "campaign" || urlSession || urlJoin) {
        switchTab("campaign", { scrollTop: false });
      } else if (urlTab === "studio") {
        switchTab("studio", { scrollTop: false });
      } else if (urlTab === "archive") {
        switchTab("archive", { scrollTop: false });
      }

      const resp = await fetch("/api/campaigns");
      const data = await resp.json();
      campState.campaigns = data.campaigns || [];
      if (campState.campaigns.length) {
        renderLobby(campState.campaigns[0]);
        loadLeaderboard(campState.campaigns[0].campaign_id);
      }
      if (urlJoin) {
        if (cEls.joinCodeInput) cEls.joinCodeInput.value = urlJoin;
        await performJoinByCode(urlJoin, "扫码队友");
        return;
      }
      const targetSid = urlSession || localStorage.getItem(CAMP_STORAGE_KEY);
      if (targetSid) {
        const sResp = await fetch(`/api/campaigns/session/${encodeURIComponent(targetSid)}`);
        if (sResp.ok) {
          const sess = await sResp.json();
          localStorage.setItem(CAMP_STORAGE_KEY, sess.session_id);
          renderCampaignSession(sess);
        } else if (!urlSession) {
          localStorage.removeItem(CAMP_STORAGE_KEY);
        }
      }
    } catch (_) {}
  }

  // ==================== STUDIO MODE LOGIC ====================
  const state = {
    selectedFile: null,
    selectedSamplePath: null,
    selectedPreviewUrl: null,
    currentPuzzle: null,
    classificationBySource: {},
    ciphers: [],
    modes: [],
    isGenerating: false,
    timerHandle: null,
    stepHandle: null,
    frameObserver: null,
  };

  const els = {
    statDevice: document.getElementById("statDevice"),
    statLora: document.getElementById("statLora"),
    statKb: document.getElementById("statKb"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    previewImg: document.getElementById("previewImg"),
    previewName: document.getElementById("previewName"),
    clearPhotoBtn: document.getElementById("clearPhotoBtn"),
    samplesGrid: document.getElementById("samplesGrid"),
    sampleCountHint: document.getElementById("sampleCountHint"),
    modeSelect: document.getElementById("modeSelect"),
    cipherSelect: document.getElementById("cipherSelect"),
    genreSelect: document.getElementById("genreSelect"),
    difficultySelect: document.getElementById("difficultySelect"),
    secretInput: document.getElementById("secretInput"),
    fullDiagCheck: document.getElementById("fullDiagCheck"),
    advSummaryTag: document.getElementById("advSummaryTag"),
    generateBtn: document.getElementById("generateBtn"),
    loadingPanel: document.getElementById("loadingPanel"),
    loadingMainText: document.getElementById("loadingMainText"),
    loadingTimer: document.getElementById("loadingTimer"),
    errorBanner: document.getElementById("errorBanner"),
    stagePanel: document.getElementById("stagePanel"),
    stageTitle: document.getElementById("stageTitle"),
    stageCipherPill: document.getElementById("stageCipherPill"),
    stageElapsedPill: document.getElementById("stageElapsedPill"),
    stageCompositeBar: document.getElementById("stageCompositeBar"),
    stageCompositeLabel: document.getElementById("stageCompositeLabel"),
    stageCompositeChips: document.getElementById("stageCompositeChips"),
    stageCompositeNote: document.getElementById("stageCompositeNote"),
    coopRoleABtn: document.getElementById("studioCoopRoleABtn"),
    coopRoleBBtn: document.getElementById("studioCoopRoleBBtn"),
    coopCopyBBtn: document.getElementById("studioCoopCopyBBtn"),
    coopBar: document.getElementById("studioCoopBar"),
    coopCopyABtn: document.getElementById("studioCoopCopyABtn"),
    coopCopyBLinkBtn: document.getElementById("studioCoopCopyBLinkBtn"),
    coopCopySingleBBtn: document.getElementById("studioCoopCopySingleBBtn"),
    coopOpenBBtn: document.getElementById("studioCoopOpenBBtn"),
    rerollBtn: document.getElementById("rerollBtn"),
    openNewTabBtn: document.getElementById("openNewTabBtn"),
    downloadCardBtn: document.getElementById("downloadCardBtn"),
    puzzleFrame: document.getElementById("puzzleFrame"),
    historyContainer: document.getElementById("historyContainer"),
    historyCountHint: document.getElementById("historyCountHint"),
  };

  function showError(msg) {
    if (!msg) {
      els.errorBanner.classList.remove("visible");
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.add("visible");
  }

  const PH_CIPHERS = new Set([
    "puzzle_hunt",
    "facade_star_battle",
    "facade_nonogram",
    "arch_isis_extract",
    "arch_logic_zebra",
    "facade_slitherlink",
    "hanzi_dropquote",
    "photo_aha_rebus",
    "asymmetric_coop",
  ]);
  const GS_CIPHERS = new Set([
    "grand_synthesis",
    "greek_polybius_manuscript",
    "alchemy_pigpen_astrolabe",
    "periodic_morse_telegraph",
    "oriental_bagua_architecture",
  ]);
  const PN_CIPHERS = new Set(["photo_native", "tracing_overlay", "witness_trace", "gorogoa_slices"]);

  function syncPhotoNativePills() {
    const cur = els.cipherSelect.value;
    document.querySelectorAll("[data-pn-cipher]").forEach(btn => {
      btn.classList.toggle("active", btn.getAttribute("data-pn-cipher") === cur);
    });
    if (PH_CIPHERS.has(cur)) switchPresetDeck("ph");
    else if (GS_CIPHERS.has(cur)) switchPresetDeck("gs");
  }

  document.querySelectorAll("[data-pn-cipher]").forEach(btn => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-pn-cipher") || "grand_synthesis";
      els.cipherSelect.value = target;
      syncPhotoNativePills();
      updateAdvSummary();
    });
  });

  function updateAdvSummary() {
    const m = els.modeSelect.value;
    const c = els.cipherSelect.value;
    const g = els.genreSelect.value;
    const d = els.difficultySelect.value;
    syncPhotoNativePills();
    if (m === "auto" && c === "grand_synthesis" && g === "all" && d === "normal" && !els.secretInput.value.trim()) {
      els.advSummaryTag.textContent = "全维综合默认 · cipher=grand_synthesis";
    } else {
      const parts = [`mode=${m}`, `cipher=${c}`];
      if (g !== "all") parts.push(`genre=${g}`);
      if (d !== "normal") parts.push(`difficulty=${d}`);
      if (els.secretInput.value.trim()) parts.push("自定义密码");
      els.advSummaryTag.textContent = parts.join(" · ");
    }
  }

  function renderCipherOptions(filterMode) {
    const prev = els.cipherSelect.value || "grand_synthesis";
    els.cipherSelect.innerHTML = "";
    const phOpt = document.createElement("option");
    phOpt.value = "puzzle_hunt";
    phOpt.textContent = "puzzle_hunt · PuzzleCat 解谜工坊智能轮换";
    els.cipherSelect.appendChild(phOpt);

    const gsOpt = document.createElement("option");
    gsOpt.value = "grand_synthesis";
    gsOpt.textContent = "grand_synthesis · 全维综合档案智能轮换（默认）";
    els.cipherSelect.appendChild(gsOpt);

    const pnOpt = document.createElement("option");
    pnOpt.value = "photo_native";
    pnOpt.textContent = "photo_native · 实景画布智能轮换";
    els.cipherSelect.appendChild(pnOpt);

    const autoOpt = document.createElement("option");
    autoOpt.value = "auto";
    autoOpt.textContent = "auto · 经典几何密码轮换";
    els.cipherSelect.appendChild(autoOpt);

    const groups = filterMode && filterMode !== "auto"
      ? state.modes.filter(m => m.id === filterMode || m.id === "puzzle_hunt" || m.id === "grand_synthesis" || m.id === "photo_native")
      : state.modes;

    groups.forEach(modeObj => {
      const og = document.createElement("optgroup");
      og.label = `${modeObj.title} (${modeObj.id})`;
      state.ciphers
        .filter(c => c.mode === modeObj.id)
        .forEach(c => {
          const opt = document.createElement("option");
          opt.value = c.name;
          opt.textContent = `${c.display_name} (${c.name})`;
          og.appendChild(opt);
        });
      els.cipherSelect.appendChild(og);
    });

    if (Array.from(els.cipherSelect.options).some(o => o.value === prev)) {
      els.cipherSelect.value = prev;
    } else {
      els.cipherSelect.value = "grand_synthesis";
    }
    updateAdvSummary();
  }

  function setSelectedPhoto({ file = null, samplePath = null, previewUrl = null, label = "" }) {
    if (state.selectedPreviewUrl && state.selectedPreviewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.selectedPreviewUrl);
    }
    state.selectedFile = file;
    state.selectedSamplePath = samplePath;
    state.selectedPreviewUrl = previewUrl;

    document.querySelectorAll(".sample-card").forEach(card => {
      card.classList.toggle("active", Boolean(samplePath) && card.dataset.samplePath === samplePath);
    });

    if (previewUrl) {
      els.previewImg.src = previewUrl;
      els.previewName.textContent = label || "已选择照片";
      els.dropzone.classList.add("has-preview");
    } else {
      els.previewImg.removeAttribute("src");
      els.previewName.textContent = "未选择图片";
      els.dropzone.classList.remove("has-preview");
    }
    showError("");
  }

  async function handleLocalFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("请选择有效的图片文件（JPG / PNG / WebP）。");
      return;
    }
    const origKb = (file.size / 1024).toFixed(0);
    const readyFile = await compressImageFile(file);
    const finalKb = (readyFile.size / 1024).toFixed(0);
    const url = URL.createObjectURL(readyFile);
    const sizeLabel = readyFile !== file ? `${finalKb} KB，已由 ${origKb} KB 压缩` : `${finalKb} KB`;
    setSelectedPhoto({
      file: readyFile,
      samplePath: null,
      previewUrl: url,
      label: `${readyFile.name} (${sizeLabel})`,
    });
  }

  els.dropzone.addEventListener("click", (ev) => {
    if (ev.target === els.clearPhotoBtn) return;
    els.fileInput.click();
  });
  els.dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files[0]) {
      handleLocalFile(els.fileInput.files[0]);
    }
  });
  els.clearPhotoBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    els.fileInput.value = "";
    setSelectedPhoto({});
    els.fileInput.click();
  });
  ["dragenter", "dragover"].forEach(evt => {
    els.dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(evt => {
    els.dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (ev) => {
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleLocalFile(file);
  });

  els.modeSelect.addEventListener("change", () => renderCipherOptions(els.modeSelect.value));
  [els.cipherSelect, els.genreSelect, els.difficultySelect, els.secretInput].forEach(el => {
    el.addEventListener("change", updateAdvSummary);
    el.addEventListener("input", updateAdvSummary);
  });

  function startLoadingAnimation() {
    state.isGenerating = true;
    els.generateBtn.disabled = true;
    els.rerollBtn.disabled = true;
    els.loadingPanel.classList.add("visible");
    const stepTexts = [
      "正在提取 3D 深度与建筑线框...",
      "正在检索文学意象与象形汉字...",
      "正在编织交互密码卡...",
    ];
    const stepEls = Array.from(els.loadingPanel.querySelectorAll(".load-step"));
    let activeIdx = 0;
    const setStep = (idx) => {
      els.loadingMainText.textContent = stepTexts[idx];
      stepEls.forEach((el, i) => {
        el.classList.toggle("done", i < idx);
        el.classList.toggle("active", i === idx);
      });
    };
    setStep(0);

    const startTs = performance.now();
    els.loadingTimer.textContent = "0.0s";
    state.timerHandle = setInterval(() => {
      const sec = (performance.now() - startTs) / 1000;
      els.loadingTimer.textContent = `${sec.toFixed(1)}s`;
    }, 100);
    state.stepHandle = setInterval(() => {
      if (activeIdx < stepTexts.length - 1) {
        activeIdx += 1;
        setStep(activeIdx);
      }
    }, 1400);
  }

  function stopLoadingAnimation() {
    state.isGenerating = false;
    els.generateBtn.disabled = false;
    els.rerollBtn.disabled = false;
    els.loadingPanel.classList.remove("visible");
    if (state.timerHandle) clearInterval(state.timerHandle);
    if (state.stepHandle) clearInterval(state.stepHandle);
    state.timerHandle = null;
    state.stepHandle = null;
  }

  function syncIframeHeight() {
    try {
      const doc = els.puzzleFrame.contentDocument;
      if (!doc || !doc.body) return;
      const h = Math.max(doc.documentElement.scrollHeight, doc.body.scrollHeight, 680);
      els.puzzleFrame.style.height = `${h + 24}px`;
    } catch (_) {}
  }

  els.puzzleFrame.addEventListener("load", () => {
    syncIframeTheme(els.puzzleFrame, getCurrentTheme());
    syncIframeHeight();
    try {
      const doc = els.puzzleFrame.contentDocument;
      if (!doc || !doc.body) return;
      if (state.frameObserver) state.frameObserver.disconnect();
      const mo = new MutationObserver(() => syncIframeHeight());
      mo.observe(doc.body, { childList: true, subtree: true, attributes: true });
      state.frameObserver = mo;
      doc.querySelectorAll("details").forEach(d => d.addEventListener("toggle", syncIframeHeight));
      doc.querySelectorAll("img").forEach(img => img.addEventListener("load", syncIframeHeight));
    } catch (_) {}
  });

  function renderCompositeBar(puzzle) {
    const srcKey = puzzle.source_path || "";
    if (puzzle.classification && Array.isArray(puzzle.classification.candidates) && srcKey) {
      state.classificationBySource[srcKey] = puzzle.classification;
    }
    const cls = (puzzle.classification && Array.isArray(puzzle.classification.candidates))
      ? puzzle.classification
      : (srcKey ? state.classificationBySource[srcKey] : null);

    if (!cls || !Array.isArray(cls.candidates) || !cls.candidates.length) {
      els.stageCompositeBar.classList.add("hidden");
      return;
    }

    const activeMode = puzzle.mode || "";
    const isDualCipher = puzzle.cipher === "dual_geo_chain";
    const visible = cls.candidates.filter((c, i) => i < 2 || Number(c.clip_score || 0) >= 0.14 || c.active || c.mode === activeMode);
    els.stageCompositeLabel.textContent = (cls.dual_geo_ready || cls.is_composite)
      ? "检测到复合几何特征（点击切换视角）："
      : "几何特征分布：";
    els.stageCompositeNote.textContent = cls.arbitrated
      ? (cls.arbitration_reason || "OpenCV 几何仲裁已优先启用显著特征")
      : (cls.multilabel ? "多标签模式（Sigmoid 置信度）" : "");

    els.stageCompositeChips.innerHTML = "";
    visible.forEach(c => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isActive = !isDualCipher && c.mode === activeMode;
      btn.className = `composite-chip${isActive ? " active" : ""}`;
      const useSig = Boolean(cls.multilabel && c.sigmoid_score != null);
      const pct = Math.round(Number(useSig ? c.sigmoid_score : (c.clip_score || 0)) * 100);
      const geoTag = c.geo_reliable ? " · CV✓" : "";
      btn.innerHTML = `<span>${escapeHtml(c.label)}</span><span class="chip-pct">${pct}%${geoTag}</span>${isActive ? "<span>✓</span>" : ""}`;
      btn.title = isActive ? "当前出题模式" : `切换为「${c.label}」视角重出谜题`;
      if (!isActive) {
        btn.addEventListener("click", () => submitGenerate({ overrideMode: c.mode }));
      }
      els.stageCompositeChips.appendChild(btn);
    });

    if (cls.dual_geo_ready || cls.is_composite || visible.length >= 2) {
      const dualBtn = document.createElement("button");
      dualBtn.type = "button";
      dualBtn.className = `composite-chip${isDualCipher ? " active" : ""}`;
      dualBtn.style.borderColor = "var(--border-brass-strong)";
      dualBtn.style.color = "var(--brass-bright)";
      const pairA = visible[0] ? visible[0].label : "几何A";
      const pairB = visible[1] ? visible[1].label : "几何B";
      dualBtn.innerHTML = `<span>一图双关（${escapeHtml(pairA)} × ${escapeHtml(pairB)}）</span>${isDualCipher ? "<span>✓</span>" : ""}`;
      dualBtn.title = "同时利用画面里的两种几何结构生成两重连环谜题";
      if (!isDualCipher) {
        dualBtn.addEventListener("click", () => submitGenerate({ overrideCipher: "dual_geo_chain" }));
      }
      els.stageCompositeChips.appendChild(dualBtn);
    }
    els.stageCompositeBar.classList.remove("hidden");
  }

  function showPuzzleOnStage(puzzle, { openTab = true } = {}) {
    state.currentPuzzle = puzzle;
    studioStepStageBtn.disabled = false;
    studioStageReadyDot.classList.remove("hidden");

    els.stageTitle.textContent = puzzle.riddle_title || "实时谜题卡";
    const diffTag = puzzle.difficulty === "mastermind" ? " · MASTERMIND" : (puzzle.difficulty === "hard" ? " · HARD" : "");
    els.stageCipherPill.textContent = `${puzzle.cipher_display_name || puzzle.cipher}${diffTag}`;
    els.stageElapsedPill.textContent = puzzle.elapsed_sec != null ? `${puzzle.elapsed_sec}s` : puzzle.puzzle_id;

    const hasCoop = Boolean(puzzle.role_a_card_url && puzzle.role_b_card_url);
    const cardUrl = hasCoop ? puzzle.role_a_card_url : (puzzle.card_url || "#");
    els.openNewTabBtn.href = cardUrl;
    els.downloadCardBtn.href = cardUrl;
    els.downloadCardBtn.setAttribute("download", `${puzzle.puzzle_id || "city_geo_puzzle"}.html`);
    els.puzzleFrame.src = cardUrl;

    const copyStudioLink = (relUrl, okMsg, promptLabel) => {
      const fullUrl = new URL(relUrl, window.location.origin).href;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(fullUrl).then(() => showToast(okMsg));
      } else {
        window.prompt(promptLabel, fullUrl);
      }
    };
    const setStudioCoopRole = (role) => {
      const isB = role === "b";
      const targetUrl = isB ? puzzle.role_b_card_url : puzzle.role_a_card_url;
      els.puzzleFrame.src = targetUrl;
      els.openNewTabBtn.href = targetUrl;
      els.downloadCardBtn.href = targetUrl;
      if (els.coopRoleABtn) els.coopRoleABtn.classList.toggle("btn-brass-ghost", !isB);
      if (els.coopRoleBBtn) els.coopRoleBBtn.classList.toggle("btn-brass-ghost", isB);
    };
    if (els.coopBar) els.coopBar.classList.toggle("hidden", !hasCoop);
    if (els.coopRoleABtn && els.coopRoleBBtn && els.coopCopyBBtn) {
      els.coopRoleABtn.classList.toggle("hidden", !hasCoop);
      els.coopRoleBBtn.classList.toggle("hidden", !hasCoop);
      els.coopCopyBBtn.classList.toggle("hidden", !hasCoop);
      if (hasCoop) {
        els.coopRoleABtn.classList.add("btn-brass-ghost");
        els.coopRoleBBtn.classList.remove("btn-brass-ghost");
        els.coopRoleABtn.onclick = () => setStudioCoopRole("a");
        els.coopRoleBBtn.onclick = () => setStudioCoopRole("b");
        els.coopCopyBBtn.onclick = () => copyStudioLink(puzzle.role_b_card_url, "已复制队友 B 隔离链接，发给队友手机即可开玩！", "复制以下链接发给队友（档案员 B）：");
        if (els.coopCopyABtn) els.coopCopyABtn.onclick = () => copyStudioLink(puzzle.role_a_card_url, "已复制观测员 A 隔离链接", "复制观测员 A 链接：");
        if (els.coopCopyBLinkBtn) els.coopCopyBLinkBtn.onclick = () => copyStudioLink(puzzle.role_b_card_url, "已复制档案员 B 隔离链接", "复制档案员 B 链接：");
        if (els.coopCopySingleBBtn) {
          const singleB = (puzzle.coop_links && puzzle.coop_links.single_page_role_b_url) || `${puzzle.card_url}?role=b`;
          els.coopCopySingleBBtn.onclick = () => copyStudioLink(singleB, "已复制单页 ?role=b 链接", "复制单页 ?role=b 链接：");
        }
        if (els.coopOpenBBtn) els.coopOpenBBtn.href = puzzle.role_b_card_url;
      }
    }
    renderCompositeBar(puzzle);

    document.querySelectorAll(".history-card").forEach(card => {
      card.classList.toggle("active", card.dataset.puzzleId === puzzle.puzzle_id);
    });

    if (openTab) {
      switchTab("studio", { scrollTop: false });
      switchStudioView("stage");
    }
  }

  async function submitGenerate({ reroll = false, overrideMode = null, overrideCipher = null } = {}) {
    if (state.isGenerating) return;
    showError("");

    const fd = new FormData();
    if (overrideCipher && state.currentPuzzle && state.currentPuzzle.source_path) {
      fd.append("sample_path", state.currentPuzzle.source_path);
      fd.append("mode", "auto");
      fd.append("cipher", overrideCipher);
    } else if (overrideMode && state.currentPuzzle && state.currentPuzzle.source_path) {
      fd.append("sample_path", state.currentPuzzle.source_path);
      fd.append("mode", overrideMode);
      fd.append("cipher", "auto");
    } else if (reroll && state.currentPuzzle && state.currentPuzzle.source_path) {
      fd.append("sample_path", state.currentPuzzle.source_path);
      fd.append("mode", state.currentPuzzle.mode || els.modeSelect.value);
      const curCipher = state.currentPuzzle.cipher || "";
      const isCurPh = PH_CIPHERS.has(curCipher);
      const isCurGs = GS_CIPHERS.has(curCipher);
      const isCurPn = PN_CIPHERS.has(curCipher);
      fd.append("cipher", isCurPh ? "puzzle_hunt" : (isCurGs ? "grand_synthesis" : (isCurPn ? "photo_native" : "auto")));
      if (state.currentPuzzle.cipher) {
        fd.append("exclude_cipher", state.currentPuzzle.cipher);
      }
    } else if (state.selectedFile) {
      fd.append("file", state.selectedFile, state.selectedFile.name);
      fd.append("mode", els.modeSelect.value);
      fd.append("cipher", els.cipherSelect.value);
    } else if (state.selectedSamplePath) {
      fd.append("sample_path", state.selectedSamplePath);
      fd.append("mode", els.modeSelect.value);
      fd.append("cipher", els.cipherSelect.value);
    } else {
      showError("请先拖拽/选择一张照片，或点击下方内置建筑样例。");
      return;
    }

    fd.append("genre", els.genreSelect.value);
    fd.append("difficulty", els.difficultySelect.value);
    if (els.secretInput.value.trim()) {
      fd.append("secret", els.secretInput.value.trim());
    }
    fd.append("full_diagnostic", els.fullDiagCheck.checked ? "true" : "false");

    if (reroll || overrideMode || overrideCipher) {
      showToast("正在重新编织谜题，请稍候...");
    }
    startLoadingAnimation();
    try {
      const resp = await fetch("/api/generate", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `出题请求失败 (HTTP ${resp.status})`);
      }
      if (data.source_path) {
        state.selectedSamplePath = data.source_path;
        state.selectedFile = null;
      }
      if (data.puzzle_id) {
        try {
          const raw = window.localStorage.getItem("city_geo_my_puzzle_ids");
          const ids = raw ? JSON.parse(raw) : [];
          const nextIds = [data.puzzle_id, ...ids.filter((id) => id !== data.puzzle_id)].slice(0, 48);
          window.localStorage.setItem("city_geo_my_puzzle_ids", JSON.stringify(nextIds));
        } catch (_) {}
      }
      showPuzzleOnStage(data, { openTab: true });
      loadHistory();
    } catch (err) {
      showError(err.message || "出题失败，请检查终端日志。");
      switchStudioView("compose");
    } finally {
      stopLoadingAnimation();
    }
  }

  els.generateBtn.addEventListener("click", () => submitGenerate({ reroll: false }));
  els.rerollBtn.addEventListener("click", () => submitGenerate({ reroll: true }));
  const quickStartBtn = document.getElementById("quickStartFirstStageBtn");
  if (quickStartBtn) {
    quickStartBtn.addEventListener("click", () => {
      const gridSample = els.samplesGrid && (els.samplesGrid.querySelector('.sample-card[data-sample-path*="grid"]') || els.samplesGrid.querySelector(".sample-card"));
      if (gridSample) {
        gridSample.click();
        showToast("已载入网格立面首关样图，正在生成 3 分钟体验题卡…");
        submitGenerate({ overrideMode: "grid", overrideCipher: "facade_star_battle" });
      } else {
        showToast("样例库仍在加载，请稍候重试");
      }
    });
  }

  function formatShortTime(iso) {
    if (!iso) return "";
    try {
      const d = new Date(iso);
      const pad = (n) => String(n).padStart(2, "0");
      return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    } catch (_) {
      return iso;
    }
  }

  async function loadHistory() {
    try {
      let myIds = [];
      try {
        const raw = window.localStorage.getItem("city_geo_my_puzzle_ids");
        if (raw) myIds = JSON.parse(raw).filter(Boolean);
      } catch (_) {}
      let items = [];
      if (myIds.length) {
        const resp = await fetch(`/api/history?limit=24&puzzle_ids=${encodeURIComponent(myIds.join(","))}`);
        if (resp.ok) {
          const data = await resp.json();
          items = data.items || [];
        }
      } else if (typeof adminFetch === "function" && window.localStorage.getItem("city_geo_admin_token")) {
        const resp = await adminFetch("/api/history?limit=24");
        if (resp.ok) {
          const data = await resp.json();
          items = data.items || [];
        }
      }
      const histBadge = document.getElementById("archiveHistoryBadge");
      if (histBadge) histBadge.textContent = String(items.length);
      const hmHist = document.getElementById("homeMetricHistory");
      if (hmHist) hmHist.textContent = `${items.length} 道`;
      const homeArchiveMeta = document.getElementById("homeArchiveMeta");
      if (homeArchiveMeta) homeArchiveMeta.textContent = `${items.length} 道历史谜题 · 实时榜单`;

      els.historyCountHint.textContent = items.length
        ? `共 ${items.length} 条记录 · 点击任意卡片即可在谜题舞台打开重玩`
        : "生成第一道谜题后将自动保存在此处";

      if (!items.length) {
        els.historyContainer.innerHTML = '<div class="empty-state">暂无历史出题记录，前往「出题工坊」上传一张建筑照片开始创作。</div>';
        return;
      }

      const grid = document.createElement("div");
      grid.className = "history-grid";
      items.forEach(item => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-card";
        btn.dataset.puzzleId = item.puzzle_id || "";
        if (state.currentPuzzle && state.currentPuzzle.puzzle_id === item.puzzle_id) {
          btn.classList.add("active");
        }
        const thumbUrl = item.source_url || "";
        btn.innerHTML = `
          <div class="history-thumb-wrap">
            ${thumbUrl ? `<img class="history-thumb" src="${escapeHtml(thumbUrl)}" alt="" loading="lazy" />` : ""}
            <span class="history-badge">${escapeHtml(item.cipher_display_name || item.cipher)}</span>
          </div>
          <div class="history-body">
            <div class="history-title">${escapeHtml(item.riddle_title || item.puzzle_id)}</div>
            <div class="history-sub">
              <span>${escapeHtml(item.mode_title || item.mode)}${item.difficulty === "mastermind" ? " · MASTERMIND" : (item.difficulty === "hard" ? " · HARD" : "")}</span>
              <span>${escapeHtml(formatShortTime(item.created_at))}</span>
            </div>
          </div>
        `;
        btn.addEventListener("click", () => {
          if (item.source_url && item.source_path) {
            setSelectedPhoto({
              samplePath: item.source_path,
              previewUrl: item.source_url,
              label: `历史照片 · ${item.puzzle_id}`,
            });
          }
          showPuzzleOnStage(item, { openTab: true });
        });
        grid.appendChild(btn);
      });
      els.historyContainer.innerHTML = "";
      els.historyContainer.appendChild(grid);
    } catch (_) {
      els.historyContainer.innerHTML = '<div class="empty-state">历史记录加载失败。</div>';
    }
  }

  async function bootstrap() {
    try {
      const [healthRes, ciphersRes, samplesRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/ciphers"),
        fetch("/api/samples"),
      ]);
      const health = await healthRes.json();
      const ciphersData = await ciphersRes.json();
      const samplesData = await samplesRes.json();

      const devStr = `${health.device || "CPU"}${health.low_memory ? " · 低显存" : ""}`;
      const loraStr = health.clip_lora_enabled ? "LoRA" : "Zero-Shot";
      const kbStr = `${health.kb_count || 0} 典籍 · ${health.cipher_count || 14} 玩法`;

      els.statDevice.textContent = devStr;
      els.statLora.textContent = loraStr;
      els.statKb.textContent = kbStr;

      const hmDev = document.getElementById("homeMetricDevice");
      if (hmDev) hmDev.textContent = `${devStr} · ${loraStr}`;
      const hmKb = document.getElementById("homeMetricKb");
      if (hmKb) hmKb.textContent = kbStr;
      const homeStudioMeta = document.getElementById("homeStudioMeta");
      if (homeStudioMeta) homeStudioMeta.textContent = `${health.cipher_count || 14} 种交互密码玩法`;

      if (Array.isArray(health.genres)) {
        els.genreSelect.innerHTML = "";
        health.genres.forEach(g => {
          const opt = document.createElement("option");
          opt.value = g.id;
          opt.textContent = g.label;
          els.genreSelect.appendChild(opt);
        });
      }

      state.ciphers = ciphersData.ciphers || [];
      state.modes = ciphersData.modes || [];
      renderCipherOptions("auto");

      const samples = samplesData.samples || [];
      els.sampleCountHint.textContent = samples.length ? `${samples.length} 张样例` : "";
      els.samplesGrid.innerHTML = "";
      samples.forEach(s => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "sample-card";
        card.dataset.samplePath = s.sample_path;
        card.title = `${s.category_label} · ${s.filename}`;
        card.innerHTML = `
          <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.category_label)}" loading="lazy" />
          <span class="sample-tag">${escapeHtml(s.category_label)}</span>
        `;
        card.addEventListener("click", () => {
          els.fileInput.value = "";
          setSelectedPhoto({
            samplePath: s.sample_path,
            previewUrl: s.url,
            label: `样例图 · ${s.category_label}`,
          });
        });
        els.samplesGrid.appendChild(card);
      });
    } catch (err) {
      showError("无法连接后端服务，请确认 web_app.py 正在运行。");
    }
    loadHistory();
    await bootstrapCampaign();
    initRouteBuilder();
    initFieldUxEnhancements();
  }

  // ==================== P3: EXPEDITION REPLAY, CANVAS POSTER & FIELD UX ====================
  const p3State = {
    replayData: null,
    deferredInstallPrompt: null,
  };

  const p3Els = {
    netBanner: document.getElementById("netStatusBanner"),
    pwaBanner: document.getElementById("pwaInstallBanner"),
    pwaInstallBtn: document.getElementById("pwaInstallBtn"),
    pwaDismissBtn: document.getElementById("pwaDismissBtn"),
    replaySummary: document.getElementById("certReplaySummary"),
    replayTimeline: document.getElementById("certReplayTimeline"),
    genPosterBtn: document.getElementById("certGenPosterBtn"),
    downloadPosterBtn: document.getElementById("certDownloadPosterBtn"),
    posterWrap: document.getElementById("certPosterWrap"),
    posterCanvas: document.getElementById("certPosterCanvas"),
  };

  async function loadSessionReplay(sessionId) {
    if (!sessionId || !p3Els.replayTimeline) return;
    p3Els.replayTimeline.innerHTML = "";
    if (p3Els.posterWrap) p3Els.posterWrap.classList.add("hidden");
    if (p3Els.downloadPosterBtn) p3Els.downloadPosterBtn.classList.add("hidden");
    try {
      const resp = await fetch(`/api/campaigns/session/${encodeURIComponent(sessionId)}/replay`);
      if (!resp.ok) return;
      const data = await resp.json();
      p3State.replayData = data;
      const distKm = ((Number(data.total_distance_m) || 0) / 1000).toFixed(2);
      const rankTxt = data.rank ? ` · 当前榜单第 ${data.rank} 名` : "";
      if (p3Els.replaySummary) {
        p3Els.replaySummary.textContent = `实测轨迹里程约 ${distKm} km · 共 ${(data.members || []).length || 1} 名队员完赛${rankTxt}`;
      }
      const statusMap = {
        solved: { label: "已攻克", cls: "tag-emerald" },
        skipped: { label: "应急放行", cls: "tag-brass" },
        in_progress: { label: "进行中", cls: "tag-teal" },
        locked: { label: "未解锁", cls: "" },
      };
      (data.timeline || []).forEach((item) => {
        const st = statusMap[item.status] || statusMap.locked;
        const card = document.createElement("div");
        card.className = "replay-item";
        const gpsText = item.gps_distance_m != null ? ` · GPS ${Math.round(item.gps_distance_m)}m` : "";
        card.innerHTML = `
          <div class="replay-item-head">
            <span class="tag tag-brass">${escapeHtml(item.code)}</span>
            <span class="tag ${st.cls}">${escapeHtml(st.label)}</span>
          </div>
          <div class="replay-item-title">${escapeHtml(item.name)}</div>
          <div class="replay-item-meta">${escapeHtml(item.expected_mode_label)} · +${Number(item.score_earned || 0)}分${item.fragment_char ? ` · 残片「${escapeHtml(item.fragment_char)}」` : ""}${escapeHtml(gpsText)}</div>
        `;
        p3Els.replayTimeline.appendChild(card);
      });
    } catch (_) {}
  }

  function renderExpeditionPoster(replay) {
    const canvas = p3Els.posterCanvas;
    if (!canvas || !replay) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;

    // 1. Obsidian gradient background
    const bg = ctx.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, "#07090d");
    bg.addColorStop(0.5, "#0d121d");
    bg.addColorStop(1, "#07090d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Subtle brass grid
    ctx.strokeStyle = "rgba(214, 178, 110, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 60; x < W; x += 60) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 60; y < H; y += 60) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    // Astrolabe glow circle top-right
    ctx.strokeStyle = "rgba(214, 178, 110, 0.14)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(W - 140, 210, 170, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(W - 140, 210, 118, 0, Math.PI * 2); ctx.stroke();

    // Double brass surveying frame
    ctx.strokeStyle = "rgba(214, 178, 110, 0.55)";
    ctx.lineWidth = 3;
    ctx.strokeRect(42, 42, W - 84, H - 84);
    ctx.strokeStyle = "rgba(214, 178, 110, 0.22)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(56, 56, W - 112, H - 112);

    // Header kicker & title
    ctx.fillStyle = "#d6b26e";
    ctx.font = "600 22px monospace";
    ctx.fillText("CITY GEO ORIENTEERING · SURVEY RECORD", 90, 126);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 54px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText(String(replay.campaign_title || "城市几何定向").slice(0, 16), 90, 206);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "400 28px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText(`${replay.campus || "城市实景片区"} · 邀请码 ${replay.join_code || "------"}`, 90, 256);

    // Team & Members plaque
    ctx.fillStyle = "rgba(17, 21, 32, 0.9)";
    ctx.strokeStyle = "rgba(214, 178, 110, 0.36)";
    ctx.lineWidth = 2;
    ctx.fillRect(90, 300, W - 180, 148);
    ctx.strokeRect(90, 300, W - 180, 148);

    ctx.fillStyle = "#d6b26e";
    ctx.font = "600 22px monospace";
    ctx.fillText("EXPEDITION SQUAD", 122, 344);
    ctx.fillStyle = "#f2d9a2";
    ctx.font = "700 44px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText(String(replay.team_name || "探险小队").slice(0, 18), 122, 400);
    const memberNames = (replay.members || []).map((m) => m.name).filter(Boolean).join(" · ") || "领队";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "400 22px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText(`成员：${memberNames.slice(0, 36)}`, 122, 434);

    // 4 Metric cards
    const distKm = ((Number(replay.total_distance_m) || 0) / 1000).toFixed(2);
    const metrics = [
      { label: "综合得分", val: `${replay.score || 0} 分` },
      { label: "有效耗时", val: formatDuration(replay.effective_elapsed_sec || 0) },
      { label: "测绘里程", val: `${distKm} km` },
      { label: "榜单排名", val: replay.rank ? `#${replay.rank}` : "完赛" },
    ];
    const cardW = (W - 180 - 36) / 4;
    metrics.forEach((m, i) => {
      const x = 90 + i * (cardW + 12);
      const y = 478;
      ctx.fillStyle = "rgba(15, 20, 30, 0.92)";
      ctx.strokeStyle = "rgba(214, 178, 110, 0.28)";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x, y, cardW, 126);
      ctx.strokeRect(x, y, cardW, 126);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 20px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
      ctx.fillText(m.label, x + 20, y + 44);
      ctx.fillStyle = i === 0 ? "#f2d9a2" : "#5eead4";
      ctx.font = "700 34px monospace";
      ctx.fillText(m.val, x + 20, y + 96);
    });

    // WGS-84 Route Topology Canvas Panel
    const mapX = 90, mapY = 642, mapW = W - 180, mapH = 440;
    ctx.fillStyle = "rgba(6, 9, 14, 0.94)";
    ctx.strokeStyle = "rgba(94, 234, 212, 0.3)";
    ctx.lineWidth = 2;
    ctx.fillRect(mapX, mapY, mapW, mapH);
    ctx.strokeRect(mapX, mapY, mapW, mapH);

    ctx.fillStyle = "#5eead4";
    ctx.font = "600 20px monospace";
    ctx.fillText("SURVEY TRAJECTORY · WGS-84 ROUTE TOPOLOGY", mapX + 26, mapY + 42);

    const tl = Array.isArray(replay.timeline) ? replay.timeline : [];
    const pts = tl.map((t, i) => ({
      label: `0${i + 1}`,
      name: t.name || `第${i + 1}站`,
      lat: t.lat != null ? Number(t.lat) : null,
      lng: t.lng != null ? Number(t.lng) : null,
      isMeta: false,
    }));
    pts.push({
      label: "★",
      name: "终极汇合关",
      lat: replay.meta_lat != null ? Number(replay.meta_lat) : null,
      lng: replay.meta_lng != null ? Number(replay.meta_lng) : null,
      isMeta: true,
    });

    const validGeo = pts.filter((p) => p.lat !== null && p.lng !== null);
    const padX = 86, padY = 92;
    let plotted = [];
    if (validGeo.length >= 2) {
      const lats = validGeo.map((p) => p.lat);
      const lngs = validGeo.map((p) => p.lng);
      const minLat = Math.min(...lats), maxLat = Math.max(...lats);
      const minLng = Math.min(...lngs), maxLng = Math.max(...lngs);
      const spanLat = Math.max(0.0008, maxLat - minLat);
      const spanLng = Math.max(0.0008, maxLng - minLng);
      plotted = pts.map((p, i) => {
        if (p.lat === null || p.lng === null) {
          return { ...p, x: mapX + padX + ((mapW - padX * 2) * i) / Math.max(1, pts.length - 1), y: mapY + mapH - 64 };
        }
        return {
          ...p,
          x: mapX + padX + ((p.lng - minLng) / spanLng) * (mapW - padX * 2),
          y: mapY + mapH - padY - ((p.lat - minLat) / spanLat) * (mapH - padY * 2),
        };
      });
    } else {
      plotted = pts.map((p, i) => ({
        ...p,
        x: mapX + padX + ((mapW - padX * 2) * i) / Math.max(1, pts.length - 1),
        y: mapY + mapH / 2 + (i % 2 === 0 ? -45 : 45),
      }));
    }

    if (plotted.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#d6b26e";
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 8]);
      ctx.beginPath();
      plotted.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.stroke();
      ctx.restore();
    }

    plotted.forEach((p) => {
      const r = p.isMeta ? 26 : 22;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r + 14, 0, Math.PI * 2);
      ctx.strokeStyle = p.isMeta ? "rgba(214,178,110,0.3)" : "rgba(94,234,212,0.25)";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = p.isMeta ? "#d6b26e" : "#111520";
      ctx.fill();
      ctx.strokeStyle = p.isMeta ? "#f2d9a2" : "#5eead4";
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.fillStyle = p.isMeta ? "#07090d" : "#f2d9a2";
      ctx.font = "700 20px monospace";
      ctx.textAlign = "center";
      ctx.fillText(p.label, p.x, p.y + 7);

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "500 18px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
      const nm = p.name.length > 9 ? p.name.slice(0, 9) + "…" : p.name;
      ctx.fillText(nm, p.x, p.y + r + 28);
      ctx.textAlign = "left";
    });

    // Unlocked Clue Seal Vault strip
    ctx.fillStyle = "#d6b26e";
    ctx.font = "600 22px monospace";
    ctx.fillText("UNLOCKED CLUE SEALS · 线索残片印匣", 90, 1142);

    const frags = tl.map((t) => t.fragment_char).filter(Boolean);
    const fCount = Math.max(1, frags.length);
    const fW = Math.min(200, (W - 180 - (fCount - 1) * 16) / fCount);
    frags.forEach((f, idx) => {
      const fx = 90 + idx * (fW + 16);
      const fy = 1170;
      ctx.fillStyle = "rgba(214, 178, 110, 0.12)";
      ctx.strokeStyle = "rgba(214, 178, 110, 0.5)";
      ctx.lineWidth = 2;
      ctx.fillRect(fx, fy, fW, 108);
      ctx.strokeRect(fx, fy, fW, 108);
      ctx.fillStyle = "#f2d9a2";
      ctx.font = f.length > 2 ? "700 28px -apple-system, 'PingFang SC', sans-serif" : "700 40px -apple-system, 'PingFang SC', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(f, fx + fW / 2, fy + 68);
      ctx.textAlign = "left";
    });

    // Certificate quote & footer
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "italic 26px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText(`“${String(replay.certificate_quote || "以几何测绘之眼，丈量城市脉络。").slice(0, 32)}”`, 90, 1368);

    ctx.strokeStyle = "rgba(214, 178, 110, 0.25)";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(90, 1460); ctx.lineTo(W - 90, 1460); ctx.stroke();

    const completedDate = replay.completed_at ? new Date(replay.completed_at).toLocaleString() : new Date().toLocaleString();
    ctx.fillStyle = "#d6b26e";
    ctx.font = "700 28px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
    ctx.fillText("城隅几何眼 · City Geo Puzzle", 90, 1528);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "400 22px monospace";
    ctx.fillText(`RECORDED AT ${completedDate}`, 90, 1572);

    if (p3Els.posterWrap) p3Els.posterWrap.classList.remove("hidden");
    if (p3Els.downloadPosterBtn) p3Els.downloadPosterBtn.classList.remove("hidden");
  }

  function initFieldUxEnhancements() {
    // 1. Poster generator & download
    if (p3Els.genPosterBtn) {
      p3Els.genPosterBtn.addEventListener("click", async () => {
        if (!p3State.replayData && campState.session && campState.session.session_id) {
          await loadSessionReplay(campState.session.session_id);
        }
        if (!p3State.replayData) {
          showToast("暂无可生成的完赛战绩数据");
          return;
        }
        renderExpeditionPoster(p3State.replayData);
        showToast("高清纪念海报已生成！");
      });
    }
    if (p3Els.downloadPosterBtn && p3Els.posterCanvas) {
      p3Els.downloadPosterBtn.addEventListener("click", () => {
        const team = (p3State.replayData && p3State.replayData.team_name) || "squad";
        const a = document.createElement("a");
        a.href = p3Els.posterCanvas.toDataURL("image/png");
        a.download = `city_geo_poster_${team}.png`;
        a.click();
        showToast("海报 PNG 已开始下载");
      });
    }

    // 2. Network offline / online awareness
    const updateNetStatus = (isOnline) => {
      if (!p3Els.netBanner) return;
      if (!isOnline) {
        p3Els.netBanner.textContent = "⚠️ 当前处于离线状态 · 地图与已加载页面可继续浏览，恢复网络后将自动重连队伍同步";
        p3Els.netBanner.classList.remove("hidden", "online");
      } else {
        p3Els.netBanner.textContent = "✅ 网络已恢复，正在同步最新队伍进度…";
        p3Els.netBanner.classList.remove("hidden");
        p3Els.netBanner.classList.add("online");
        setTimeout(() => p3Els.netBanner.classList.add("hidden"), 3200);
        if (campState.session && campState.session.session_id) {
          connectCampaignSse(campState.session.session_id);
        }
      }
    };
    window.addEventListener("offline", () => updateNetStatus(false));
    window.addEventListener("online", () => updateNetStatus(true));
    if (navigator.onLine === false) updateNetStatus(false);

    // 3. PWA install banner
    window.addEventListener("beforeinstallprompt", (ev) => {
      ev.preventDefault();
      if (localStorage.getItem("city_geo_pwa_dismissed") === "1") return;
      p3State.deferredInstallPrompt = ev;
      if (p3Els.pwaBanner) p3Els.pwaBanner.classList.remove("hidden");
    });
    if (p3Els.pwaInstallBtn) {
      p3Els.pwaInstallBtn.addEventListener("click", async () => {
        if (!p3State.deferredInstallPrompt) return;
        p3State.deferredInstallPrompt.prompt();
        try { await p3State.deferredInstallPrompt.userChoice; } catch (_) {}
        p3State.deferredInstallPrompt = null;
        if (p3Els.pwaBanner) p3Els.pwaBanner.classList.add("hidden");
      });
    }
    if (p3Els.pwaDismissBtn) {
      p3Els.pwaDismissBtn.addEventListener("click", () => {
        localStorage.setItem("city_geo_pwa_dismissed", "1");
        if (p3Els.pwaBanner) p3Els.pwaBanner.classList.add("hidden");
      });
    }
  }

  // ==================== P2: CUSTOM ROUTE BUILDER LOGIC ====================
  const rbState = {
    checkpoints: [],
    isCustomLoaded: false,
    wizardStep: 1,
    sampleOptions: [
      "data/images/grid/grid_001.jpg",
      "data/images/symmetry/symmetry_001.jpg",
      "data/images/circle/circle_001.jpg",
      "data/images/perspective/perspective_001.jpg",
      "data/images/glyph/glyph_001.jpg",
    ],
  };

  const rbEls = {
    section: document.getElementById("routeBuilderSection"),
    openFromLobbyBtn: document.getElementById("campOpenBuilderBtn"),
    modeBadge: document.getElementById("rbModeBadge"),
    templateSelect: document.getElementById("rbTemplateSelect"),
    loadTemplateBtn: document.getElementById("rbLoadTemplateBtn"),
    newRouteBtn: document.getElementById("rbNewRouteBtn"),
    importJsonBtn: document.getElementById("rbImportJsonBtn"),
    importFileInput: document.getElementById("rbImportFileInput"),
    exportJsonBtn: document.getElementById("rbExportJsonBtn"),
    deleteRouteBtn: document.getElementById("rbDeleteRouteBtn"),
    savePublishBtn: document.getElementById("rbSavePublishBtn"),
    stepBtns: [
      document.getElementById("rbStepBtn1"),
      document.getElementById("rbStepBtn2"),
      document.getElementById("rbStepBtn3"),
    ],
    stepPanes: [
      document.getElementById("rbStepPane1"),
      document.getElementById("rbStepPane2"),
      document.getElementById("rbStepPane3"),
    ],
    prevStepBtn: document.getElementById("rbPrevStepBtn"),
    nextStepBtn: document.getElementById("rbNextStepBtn"),
    stepIndicator: document.getElementById("rbStepIndicator"),
    feedback: document.getElementById("rbFeedback"),
    campaignId: document.getElementById("rbCampaignId"),
    title: document.getElementById("rbTitle"),
    subtitle: document.getElementById("rbSubtitle"),
    campus: document.getElementById("rbCampus"),
    storyIntro: document.getElementById("rbStoryIntro"),
    topoSummary: document.getElementById("rbTopoSummary"),
    topoSvg: document.getElementById("rbTopoSvg"),
    addCheckpointBtn: document.getElementById("rbAddCheckpointBtn"),
    checkpointsList: document.getElementById("rbCheckpointsList"),
    metaTitle: document.getElementById("rbMetaTitle"),
    metaAnswers: document.getElementById("rbMetaAnswers"),
    metaLat: document.getElementById("rbMetaLat"),
    metaLng: document.getElementById("rbMetaLng"),
    metaFence: document.getElementById("rbMetaFence"),
    metaPrompt: document.getElementById("rbMetaPrompt"),
    metaHints: document.getElementById("rbMetaHints"),
    certTitle: document.getElementById("rbCertTitle"),
    certQuote: document.getElementById("rbCertQuote"),
  };

  function rbShowFeedback(msg, isError) {
    if (!rbEls.feedback) return;
    if (!msg) {
      rbEls.feedback.classList.remove("visible", "show", "fail", "ok");
      rbEls.feedback.textContent = "";
      return;
    }
    rbEls.feedback.textContent = msg;
    rbEls.feedback.classList.remove("fail", "ok");
    rbEls.feedback.classList.add("visible", isError ? "fail" : "ok");
  }

  function rbDefaultCheckpoint(idx) {
    const modes = ["grid", "symmetry", "circle", "perspective"];
    const mode = modes[idx % modes.length];
    const sampleMap = {
      grid: "data/images/grid/grid_001.jpg",
      symmetry: "data/images/symmetry/symmetry_001.jpg",
      circle: "data/images/circle/circle_001.jpg",
      perspective: "data/images/perspective/perspective_001.jpg",
      glyph: "data/images/glyph/glyph_001.jpg",
    };
    return {
      id: `cp_${String(idx + 1).padStart(2, "0")}`,
      code: `ST-${String(idx + 1).padStart(2, "0")}`,
      name: `第 ${idx + 1} 站 · 新地标`,
      location_name: "",
      lat: "",
      lng: "",
      geofence_m: 85,
      expected_mode: mode,
      recommended_cipher: "auto",
      difficulty: "normal",
      sample_image: sampleMap[mode],
      fragment_char: `密匙${idx + 1}`,
      navigation_clue: "",
      story_text: "",
      next_direction_clue: "",
    };
  }

  function rbRefreshTemplateSelect() {
    if (!rbEls.templateSelect) return;
    const prev = rbEls.templateSelect.value;
    rbEls.templateSelect.innerHTML = "";
    (campState.campaigns || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.campaign_id;
      opt.textContent = `${c.title}（${c.is_custom ? "自定义" : "内置示范"} · ${c.checkpoint_count}站）`;
      rbEls.templateSelect.appendChild(opt);
    });
    if (prev && Array.from(rbEls.templateSelect.options).some((o) => o.value === prev)) {
      rbEls.templateSelect.value = prev;
    }
  }

  function rbRenderTopoPreview() {
    if (!rbEls.topoSvg) return;
    const pts = rbState.checkpoints.map((cp, idx) => ({
      idx,
      label: `0${idx + 1}`,
      name: cp.name || `第${idx + 1}站`,
      lat: cp.lat !== "" && cp.lat !== null && !Number.isNaN(Number(cp.lat)) ? Number(cp.lat) : null,
      lng: cp.lng !== "" && cp.lng !== null && !Number.isNaN(Number(cp.lng)) ? Number(cp.lng) : null,
      fence: Number(cp.geofence_m) || 85,
      isMeta: false,
    }));
    const mLat = rbEls.metaLat && rbEls.metaLat.value !== "" ? Number(rbEls.metaLat.value) : null;
    const mLng = rbEls.metaLng && rbEls.metaLng.value !== "" ? Number(rbEls.metaLng.value) : null;
    pts.push({
      idx: -1,
      label: "★",
      name: (rbEls.metaTitle && rbEls.metaTitle.value.trim()) || "终极汇合关",
      lat: mLat !== null && !Number.isNaN(mLat) ? mLat : null,
      lng: mLng !== null && !Number.isNaN(mLng) ? mLng : null,
      fence: Number(rbEls.metaFence && rbEls.metaFence.value) || 100,
      isMeta: true,
    });

    const W = 640, H = 190, PAD = 48;
    const validGeo = pts.filter((p) => p.lat !== null && p.lng !== null);
    let coords = [];
    if (validGeo.length >= 2) {
      const lats = validGeo.map((p) => p.lat);
      const lngs = validGeo.map((p) => p.lng);
      const minLat = Math.min(...lats), maxLat = Math.max(...lats);
      const minLng = Math.min(...lngs), maxLng = Math.max(...lngs);
      const spanLat = Math.max(0.0008, maxLat - minLat);
      const spanLng = Math.max(0.0008, maxLng - minLng);
      coords = pts.map((p, i) => {
        if (p.lat === null || p.lng === null) {
          return { ...p, x: PAD + ((W - PAD * 2) * i) / Math.max(1, pts.length - 1), y: H - 28 };
        }
        const x = PAD + ((p.lng - minLng) / spanLng) * (W - PAD * 2);
        const y = H - PAD - ((p.lat - minLat) / spanLat) * (H - PAD * 2);
        return { ...p, x, y };
      });
      if (rbEls.topoSummary) rbEls.topoSummary.textContent = `已接入 ${validGeo.length}/${pts.length} 个 WGS-84 实景坐标点 · 按真实方位投影`;
    } else {
      coords = pts.map((p, i) => ({
        ...p,
        x: PAD + ((W - PAD * 2) * i) / Math.max(1, pts.length - 1),
        y: H / 2 + (i % 2 === 0 ? -18 : 18),
      }));
      if (rbEls.topoSummary) rbEls.topoSummary.textContent = `共 ${rbState.checkpoints.length} 站 + 1 终极关（填入 2 个以上经纬度即可切换为真实 WGS-84 拓扑投影）`;
    }

    const gridLines = [];
    for (let x = 64; x < W; x += 64) gridLines.push(`<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="rgba(214,178,110,0.08)" stroke-width="1"/>`);
    for (let y = 38; y < H; y += 38) gridLines.push(`<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="rgba(214,178,110,0.08)" stroke-width="1"/>`);

    const polyPts = coords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const nodesSvg = coords.map((p) => {
      const fill = p.isMeta ? "#d6b26e" : "#111520";
      const stroke = p.isMeta ? "#f2d9a2" : "#5eead4";
      const textFill = p.isMeta ? "#07090d" : "#f2d9a2";
      const r = p.isMeta ? 14 : 12;
      const shortName = p.name.length > 8 ? p.name.slice(0, 8) + "…" : p.name;
      return `
        <g class="rb-topo-node" data-idx="${p.idx}" style="cursor:pointer;">
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r + 9}" fill="none" stroke="${stroke}" stroke-opacity="0.22" stroke-dasharray="3 3"/>
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>
          <text x="${p.x.toFixed(1)}" y="${(p.y + 4).toFixed(1)}" text-anchor="middle" fill="${textFill}" font-size="10.5" font-weight="700" font-family="monospace">${p.label}</text>
          <text x="${p.x.toFixed(1)}" y="${(p.y + r + 15).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="10">${shortName.replace(/</g, "&lt;")}</text>
        </g>
      `;
    }).join("");

    rbEls.topoSvg.innerHTML = `
      ${gridLines.join("")}
      <polyline points="${polyPts}" fill="none" stroke="#d6b26e" stroke-width="1.6" stroke-dasharray="5 4" stroke-opacity="0.72"/>
      ${nodesSvg}
    `;
    rbEls.topoSvg.querySelectorAll(".rb-topo-node").forEach((g) => {
      g.addEventListener("click", () => {
        const idx = Number(g.dataset.idx);
        if (idx >= 0 && rbEls.checkpointsList) {
          const card = rbEls.checkpointsList.querySelector(`details[data-cp-idx="${idx}"]`);
          if (card) {
            card.open = true;
            card.scrollIntoView({ behavior: "smooth", block: "center" });
          }
        }
      });
    });
  }

  function rbRenderCheckpoints() {
    if (!rbEls.checkpointsList) return;
    rbEls.checkpointsList.innerHTML = "";
    const modeOptions = [
      ["grid", "网格立面 (grid)"],
      ["symmetry", "中轴对称 (symmetry)"],
      ["circle", "圆环穹顶 (circle)"],
      ["perspective", "纵深透视 (perspective)"],
      ["glyph", "象形汉字 (glyph)"],
    ];
    rbState.checkpoints.forEach((cp, idx) => {
      const det = document.createElement("details");
      det.className = "rb-cp-card";
      det.dataset.cpIdx = String(idx);
      if (idx === 0) det.open = true;

      const sampleOptsHtml = rbState.sampleOptions.map((s) => `<option value="${s}" ${cp.sample_image === s ? "selected" : ""}>${s}</option>`).join("");
      const modeOptsHtml = modeOptions.map(([val, lbl]) => `<option value="${val}" ${cp.expected_mode === val ? "selected" : ""}>${lbl}</option>`).join("");

      det.innerHTML = `
        <summary>
          <div class="rb-cp-title-row">
            <span class="tag tag-brass">ST-0${idx + 1}</span>
            <span class="rb-cp-title-text">${(cp.name || `第 ${idx + 1} 站`).replace(/</g, "&lt;")}</span>
            <span class="tag tag-teal">${cp.expected_mode || "grid"}</span>
            <span class="section-meta">残片「${(cp.fragment_char || "").replace(/</g, "&lt;")}」</span>
          </div>
          <div class="rb-cp-actions">
            <button type="button" class="btn-secondary btn-sm rb-cp-up" ${idx === 0 ? "disabled" : ""}>上移</button>
            <button type="button" class="btn-secondary btn-sm rb-cp-down" ${idx === rbState.checkpoints.length - 1 ? "disabled" : ""}>下移</button>
            <button type="button" class="btn-secondary btn-sm rb-cp-del" ${rbState.checkpoints.length <= 2 ? "disabled" : ""}>删除</button>
          </div>
        </summary>
        <div class="rb-cp-body">
          <div class="rb-grid-2">
            <div class="rb-field">
              <label>站点名称</label>
              <input type="text" class="text-input rb-in-name" value="${String(cp.name || "").replace(/"/g, "&quot;")}" maxlength="48" />
            </div>
            <div class="rb-field">
              <label>实地地标位置</label>
              <input type="text" class="text-input rb-in-loc" value="${String(cp.location_name || "").replace(/"/g, "&quot;")}" maxlength="80" />
            </div>
          </div>
          <div class="rb-grid-3">
            <div class="rb-field">
              <label>纬度 lat（WGS-84）</label>
              <input type="number" step="0.000001" class="text-input rb-in-lat" value="${cp.lat ?? ""}" placeholder="31.024720" />
            </div>
            <div class="rb-field">
              <label>经度 lng（WGS-84）</label>
              <input type="number" step="0.000001" class="text-input rb-in-lng" value="${cp.lng ?? ""}" placeholder="121.430180" />
            </div>
            <div class="rb-field">
              <label>围栏半径（米）& GPS 采点</label>
              <div style="display:flex;gap:6px;">
                <input type="number" min="20" max="500" class="text-input rb-in-fence" value="${cp.geofence_m || 85}" style="width:90px;" />
                <button type="button" class="btn-secondary btn-brass-ghost btn-sm rb-in-gps" style="flex:1;">定位采点</button>
              </div>
            </div>
          </div>
          <div class="rb-grid-3">
            <div class="rb-field">
              <label>目标建筑几何模式</label>
              <select class="text-input rb-in-mode">${modeOptsHtml}</select>
            </div>
            <div class="rb-field">
              <label>过关奖励残片（字/词）</label>
              <input type="text" class="text-input rb-in-frag" value="${String(cp.fragment_char || "").replace(/"/g, "&quot;")}" maxlength="16" />
            </div>
            <div class="rb-field">
              <label>打卡实景样本图</label>
              <select class="text-input rb-in-sample">${sampleOptsHtml}</select>
            </div>
          </div>
          <div class="rb-grid-2">
            <div class="rb-field">
              <label>实景打卡导航线索</label>
              <textarea class="rb-textarea rb-in-nav" maxlength="300">${String(cp.navigation_clue || "").replace(/</g, "&lt;")}</textarea>
            </div>
            <div class="rb-field">
              <label>本站剧情文案 / 下站指引</label>
              <textarea class="rb-textarea rb-in-story" maxlength="500">${String(cp.story_text || "").replace(/</g, "&lt;")}</textarea>
            </div>
          </div>
        </div>
      `;

      const stopToggle = (ev) => { ev.preventDefault(); ev.stopPropagation(); };
      det.querySelector(".rb-cp-up").addEventListener("click", (ev) => {
        stopToggle(ev);
        if (idx > 0) {
          [rbState.checkpoints[idx - 1], rbState.checkpoints[idx]] = [rbState.checkpoints[idx], rbState.checkpoints[idx - 1]];
          rbRenderCheckpoints();
        }
      });
      det.querySelector(".rb-cp-down").addEventListener("click", (ev) => {
        stopToggle(ev);
        if (idx < rbState.checkpoints.length - 1) {
          [rbState.checkpoints[idx + 1], rbState.checkpoints[idx]] = [rbState.checkpoints[idx], rbState.checkpoints[idx + 1]];
          rbRenderCheckpoints();
        }
      });
      det.querySelector(".rb-cp-del").addEventListener("click", (ev) => {
        stopToggle(ev);
        if (rbState.checkpoints.length <= 2) return;
        rbState.checkpoints.splice(idx, 1);
        rbRenderCheckpoints();
      });

      const bindField = (sel, key, isSummary) => {
        const el = det.querySelector(sel);
        if (!el) return;
        el.addEventListener("input", () => {
          cp[key] = el.value;
          if (isSummary) {
            const tEl = det.querySelector(".rb-cp-title-text");
            if (tEl) tEl.textContent = cp.name || `第 ${idx + 1} 站`;
          }
          rbRenderTopoPreview();
        });
      };
      bindField(".rb-in-name", "name", true);
      bindField(".rb-in-loc", "location_name", false);
      bindField(".rb-in-lat", "lat", false);
      bindField(".rb-in-lng", "lng", false);
      bindField(".rb-in-fence", "geofence_m", false);
      bindField(".rb-in-mode", "expected_mode", false);
      bindField(".rb-in-frag", "fragment_char", false);
      bindField(".rb-in-sample", "sample_image", false);
      bindField(".rb-in-nav", "navigation_clue", false);
      bindField(".rb-in-story", "story_text", false);

      det.querySelector(".rb-in-gps").addEventListener("click", () => {
        if (!navigator.geolocation) {
          rbShowFeedback("当前浏览器不支持地理定位 API", true);
          return;
        }
        showToast("正在获取当前 GPS 经纬度…");
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            const lat = Number(pos.coords.latitude.toFixed(6));
            const lng = Number(pos.coords.longitude.toFixed(6));
            cp.lat = lat;
            cp.lng = lng;
            det.querySelector(".rb-in-lat").value = String(lat);
            det.querySelector(".rb-in-lng").value = String(lng);
            rbRenderTopoPreview();
            showToast(`已采集第 ${idx + 1} 站坐标：${lat}, ${lng}`);
          },
          () => rbShowFeedback("无法获取定位，请检查浏览器位置权限或手动输入经纬度", true),
          { enableHighAccuracy: true, timeout: 8000 }
        );
      });

      rbEls.checkpointsList.appendChild(det);
    });
    rbRenderTopoPreview();
  }

  function rbPopulateForm(def, isCustom) {
    rbState.isCustomLoaded = Boolean(isCustom);
    const cid = def.campaign_id || "";
    if (rbEls.campaignId) rbEls.campaignId.value = isCustom ? cid : (cid ? `${cid}_custom` : "");
    if (rbEls.title) rbEls.title.value = isCustom ? (def.title || "") : (def.title ? `${def.title}（自定义版）` : "");
    if (rbEls.subtitle) rbEls.subtitle.value = def.subtitle || "";
    if (rbEls.campus) rbEls.campus.value = def.campus || "";
    if (rbEls.storyIntro) rbEls.storyIntro.value = def.story_intro || "";

    rbState.checkpoints = (def.checkpoints || []).map((cp, idx) => ({
      ...rbDefaultCheckpoint(idx),
      ...cp,
      lat: cp.lat ?? "",
      lng: cp.lng ?? "",
      geofence_m: cp.geofence_m || 85,
    }));
    if (rbState.checkpoints.length < 2) {
      rbState.checkpoints = [rbDefaultCheckpoint(0), rbDefaultCheckpoint(1)];
    }

    const meta = def.meta_puzzle || {};
    if (rbEls.metaTitle) rbEls.metaTitle.value = meta.title || "终极星盘汇合";
    if (rbEls.metaAnswers) rbEls.metaAnswers.value = Array.isArray(meta.accepted_answers) ? meta.accepted_answers.join(", ") : "";
    if (rbEls.metaLat) rbEls.metaLat.value = meta.lat ?? "";
    if (rbEls.metaLng) rbEls.metaLng.value = meta.lng ?? "";
    if (rbEls.metaFence) rbEls.metaFence.value = meta.geofence_m || 100;
    if (rbEls.metaPrompt) rbEls.metaPrompt.value = meta.riddle_prompt || "";
    if (rbEls.metaHints) rbEls.metaHints.value = Array.isArray(meta.hints) ? meta.hints.join("\n") : "";
    if (rbEls.certTitle) rbEls.certTitle.value = meta.certificate_title || "";
    if (rbEls.certQuote) rbEls.certQuote.value = meta.certificate_quote || "";

    if (rbEls.modeBadge) {
      rbEls.modeBadge.textContent = isCustom ? `编辑自定义路线 · ${cid}` : (cid ? `克隆自「${def.title || cid}」` : "新建自定义路线");
    }
    if (rbEls.deleteRouteBtn) {
      rbEls.deleteRouteBtn.classList.toggle("hidden", !isCustom);
    }
    rbRenderCheckpoints();
    rbShowFeedback("", false);
  }

  function rbCollectPayload() {
    return {
      campaign_id: (rbEls.campaignId && rbEls.campaignId.value || "").trim(),
      title: (rbEls.title && rbEls.title.value || "").trim(),
      subtitle: (rbEls.subtitle && rbEls.subtitle.value || "").trim(),
      campus: (rbEls.campus && rbEls.campus.value || "").trim(),
      story_intro: (rbEls.storyIntro && rbEls.storyIntro.value || "").trim(),
      checkpoints: rbState.checkpoints.map((cp, idx) => ({
        ...cp,
        id: `cp_${String(idx + 1).padStart(2, "0")}`,
        code: `ST-${String(idx + 1).padStart(2, "0")}`,
        lat: cp.lat === "" ? null : Number(cp.lat),
        lng: cp.lng === "" ? null : Number(cp.lng),
        geofence_m: Number(cp.geofence_m) || 85,
      })),
      meta_puzzle: {
        title: (rbEls.metaTitle && rbEls.metaTitle.value || "").trim() || "终极星盘汇合",
        lat: rbEls.metaLat && rbEls.metaLat.value !== "" ? Number(rbEls.metaLat.value) : null,
        lng: rbEls.metaLng && rbEls.metaLng.value !== "" ? Number(rbEls.metaLng.value) : null,
        geofence_m: Number(rbEls.metaFence && rbEls.metaFence.value) || 100,
        riddle_prompt: (rbEls.metaPrompt && rbEls.metaPrompt.value || "").trim(),
        hints: (rbEls.metaHints && rbEls.metaHints.value || "").split("\n").map((s) => s.trim()).filter(Boolean),
        accepted_answers: (rbEls.metaAnswers && rbEls.metaAnswers.value || "").split(/[,，;；\n]+/).map((s) => s.trim()).filter(Boolean),
        certificate_title: (rbEls.certTitle && rbEls.certTitle.value || "").trim(),
        certificate_quote: (rbEls.certQuote && rbEls.certQuote.value || "").trim(),
      },
    };
  }

  function rbSetWizardStep(step, { scroll = false } = {}) {
    const s = Math.max(1, Math.min(3, Number(step) || 1));
    rbState.wizardStep = s;
    const labels = ["基础信息", "站点与采点", "终极关与发布"];
    (rbEls.stepPanes || []).forEach((pane, idx) => {
      if (pane) pane.classList.toggle("hidden", idx + 1 !== s);
    });
    (rbEls.stepBtns || []).forEach((btn, idx) => {
      if (!btn) return;
      const n = idx + 1;
      btn.classList.toggle("active", n === s);
      btn.classList.toggle("done", n < s);
      btn.setAttribute("aria-selected", n === s ? "true" : "false");
    });
    if (rbEls.prevStepBtn) rbEls.prevStepBtn.disabled = s <= 1;
    if (rbEls.stepIndicator) {
      rbEls.stepIndicator.textContent = `步骤 ${s} / 3 · ${labels[s - 1]}`;
    }
    if (rbEls.nextStepBtn) {
      rbEls.nextStepBtn.classList.toggle("hidden", s >= 3);
      if (s === 1) rbEls.nextStepBtn.textContent = "下一步：站点与采点 →";
      else if (s === 2) rbEls.nextStepBtn.textContent = "下一步：终极关与发布 →";
    }
    if (rbEls.savePublishBtn) {
      rbEls.savePublishBtn.classList.toggle("hidden", s < 3);
    }
    if (s === 2) rbRenderTopoPreview();
    if (scroll && rbEls.section) {
      rbEls.section.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function initRouteBuilder() {
    if (!rbEls.section) return;
    rbRefreshTemplateSelect();
    rbPopulateForm({ checkpoints: [rbDefaultCheckpoint(0), rbDefaultCheckpoint(1)] }, false);
    rbSetWizardStep(1);

    (rbEls.stepBtns || []).forEach((btn, idx) => {
      if (btn) btn.addEventListener("click", () => rbSetWizardStep(idx + 1));
    });
    if (rbEls.prevStepBtn) {
      rbEls.prevStepBtn.addEventListener("click", () => rbSetWizardStep(rbState.wizardStep - 1, { scroll: true }));
    }
    if (rbEls.nextStepBtn) {
      rbEls.nextStepBtn.addEventListener("click", () => rbSetWizardStep(rbState.wizardStep + 1, { scroll: true }));
    }
    if (rbEls.openFromLobbyBtn) {
      rbEls.openFromLobbyBtn.addEventListener("click", () => {
        switchTab("studio", { scrollTop: true });
        switchStudioView("builder");
      });
    }
    if (rbEls.loadTemplateBtn) {
      rbEls.loadTemplateBtn.addEventListener("click", async () => {
        const cid = rbEls.templateSelect && rbEls.templateSelect.value;
        if (!cid) return;
        try {
          const resp = await adminFetch(`/api/campaigns/${encodeURIComponent(cid)}/definition`);
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "载入路线失败");
          rbPopulateForm(data.definition || {}, Boolean(data.is_custom));
          rbSetWizardStep(1);
          showToast(data.is_custom ? `已载入自定义路线「${data.definition.title}」` : `已克隆内置路线「${data.definition.title}」为草稿`);
        } catch (err) {
          rbShowFeedback(err.message || "载入路线配置失败", true);
        }
      });
    }
    if (rbEls.newRouteBtn) {
      rbEls.newRouteBtn.addEventListener("click", () => {
        rbPopulateForm({ checkpoints: [rbDefaultCheckpoint(0), rbDefaultCheckpoint(1)] }, false);
        rbSetWizardStep(1);
        showToast("已切换为空白自定义路线草稿");
      });
    }
    if (rbEls.addCheckpointBtn) {
      rbEls.addCheckpointBtn.addEventListener("click", () => {
        if (rbState.checkpoints.length >= 8) {
          rbShowFeedback("单条路线最多支持 8 个定向站点", true);
          return;
        }
        rbState.checkpoints.push(rbDefaultCheckpoint(rbState.checkpoints.length));
        rbRenderCheckpoints();
      });
    }
    if (rbEls.exportJsonBtn) {
      rbEls.exportJsonBtn.addEventListener("click", () => {
        const payload = rbCollectPayload();
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${payload.campaign_id || "custom_route"}.json`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
        showToast("已导出路线 JSON 配置文件");
      });
    }
    if (rbEls.importJsonBtn && rbEls.importFileInput) {
      rbEls.importJsonBtn.addEventListener("click", () => {
        rbEls.importFileInput.value = "";
        rbEls.importFileInput.click();
      });
      rbEls.importFileInput.addEventListener("change", async () => {
        const f = rbEls.importFileInput.files && rbEls.importFileInput.files[0];
        if (!f) return;
        try {
          const parsed = JSON.parse(await f.text());
          rbPopulateForm(parsed, false);
          showToast(`已导入路线 JSON「${parsed.title || f.name}」`);
        } catch (_) {
          rbShowFeedback("JSON 文件解析失败，请确认格式合法", true);
        }
      });
    }
    if (rbEls.savePublishBtn) {
      rbEls.savePublishBtn.addEventListener("click", async () => {
        rbShowFeedback("", false);
        const payload = rbCollectPayload();
        rbEls.savePublishBtn.disabled = true;
        try {
          const resp = await adminFetch("/api/campaigns/custom", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "保存失败");
          if (Array.isArray(data.campaigns)) {
            campState.campaigns = data.campaigns;
            rbRefreshTemplateSelect();
            const created = campState.campaigns.find((c) => c.campaign_id === data.campaign_id);
            if (created) renderLobby(created);
          }
          rbPopulateForm(data.definition || payload, true);
          rbShowFeedback(`路线「${data.definition.title}」已保存并热发布至闯关大厅！可立即切换至「城市定向闯关」开玩。`, false);
          showToast("自定义路线已发布至闯关大厅");
        } catch (err) {
          rbShowFeedback(err.message || "保存自定义路线失败", true);
        } finally {
          rbEls.savePublishBtn.disabled = false;
        }
      });
    }
    if (rbEls.deleteRouteBtn) {
      rbEls.deleteRouteBtn.addEventListener("click", async () => {
        const cid = (rbEls.campaignId && rbEls.campaignId.value || "").trim();
        if (!cid || !rbState.isCustomLoaded) return;
        if (!window.confirm(`确认删除自定义路线「${cid}」？删除后将从闯关大厅移除。`)) return;
        try {
          const resp = await adminFetch(`/api/campaigns/custom/${encodeURIComponent(cid)}`, { method: "DELETE" });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "删除失败");
          if (Array.isArray(data.campaigns)) {
            campState.campaigns = data.campaigns;
            rbRefreshTemplateSelect();
            if (campState.campaigns.length) renderLobby(campState.campaigns[0]);
          }
          rbPopulateForm({ checkpoints: [rbDefaultCheckpoint(0), rbDefaultCheckpoint(1)] }, false);
          rbShowFeedback(`已删除自定义路线「${cid}」`, false);
        } catch (err) {
          rbShowFeedback(err.message || "删除路线失败", true);
        }
      });
    }
    [rbEls.metaTitle, rbEls.metaLat, rbEls.metaLng, rbEls.metaFence].forEach((el) => {
      if (el) el.addEventListener("input", rbRenderTopoPreview);
    });
  }

  // ==================== V2 DESIGN REFINEMENT: DAYLIGHT THEME & SQUAD DRAWER ====================
  function initThemeAndDrawer() {
    // 1. Outdoor Daylight Paper Theme Toggle + PWA status bar theme-color sync
    const themeBtn = document.getElementById("themeToggleBtn");
    const themeMeta = document.querySelector('meta[name="theme-color"]');
    const applyTheme = (mode) => {
      const isDay = mode === "daylight";
      const theme = isDay ? "daylight" : "dark";
      document.documentElement.setAttribute("data-theme", theme);
      if (themeMeta) {
        themeMeta.setAttribute("content", isDay ? "#f4efe4" : "#06080c");
      }
      if (themeBtn) {
        themeBtn.textContent = isDay ? "🌙 暗黑测绘" : "☀️ 日光图纸";
        themeBtn.title = isDay ? "切换回暗黑测绘志主题" : "切换户外日光图纸高对比主题";
      }
      syncIframeTheme(cEls.puzzleFrame, theme);
      syncIframeTheme(els.puzzleFrame, theme);
    };
    applyTheme(localStorage.getItem("city_geo_theme") || "dark");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const next = document.documentElement.getAttribute("data-theme") === "daylight" ? "dark" : "daylight";
        localStorage.setItem("city_geo_theme", next);
        applyTheme(next);
        showToast(next === "daylight" ? "已切换为户外日光高对比图纸主题" : "已切换回暗黑测绘志主题");
      });
    }

    // 2. Focus-Mode Slide-Over Squad & GM Drawer (with scroll lock)
    const drawer = document.getElementById("campSquadDrawer");
    const backdrop = document.getElementById("campDrawerBackdrop");
    const openBtn = document.getElementById("campSquadDrawerBtn");
    const closeBtn = document.getElementById("campSquadDrawerCloseBtn");
    const setDrawerOpen = (open) => {
      if (!drawer || !backdrop) return;
      drawer.classList.toggle("open", open);
      backdrop.classList.toggle("hidden", !open);
      document.body.style.overflow = open ? "hidden" : "";
    };
    if (openBtn) openBtn.addEventListener("click", () => setDrawerOpen(true));
    if (closeBtn) closeBtn.addEventListener("click", () => setDrawerOpen(false));
    if (backdrop) backdrop.addEventListener("click", () => setDrawerOpen(false));
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") setDrawerOpen(false);
    });

    // Mirror SSE dot status onto compact HUD drawer button dot
    const sseDot = document.getElementById("campSseDot");
    const drawerDot = document.getElementById("campDrawerDot");
    if (sseDot && drawerDot && typeof MutationObserver !== "undefined") {
      const syncDot = () => { drawerDot.className = sseDot.className; };
      syncDot();
      new MutationObserver(syncDot).observe(sseDot, { attributes: true, attributeFilter: ["class"] });
    }
  }

  // Register PWA Service Worker for offline shell & unlocked puzzle cards
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
    });
  }

  initThemeAndDrawer();
  bootstrap();
})();
