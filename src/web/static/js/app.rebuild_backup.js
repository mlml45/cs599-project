/**
 * Minimal TradingAgents frontend rebuilt from scratch.
 */

const { createApp, ref, reactive, computed, onMounted, onUnmounted } = Vue;
const API_BASE = "/api";
const todayStr = new Date().toISOString().slice(0, 10);

function statusLabel(status) {
  return {
    pending: "等待中",
    running: "运行中",
    paused: "已暂停",
    completed: "已完成",
    failed: "失败",
    cancelled: "已取消",
  }[status] || status;
}

function modeLabel(mode) {
  return {
    single_stock: "单股票",
    serial_multi: "多股票并行",
    comparative: "多股票对比",
    portfolio: "组合投资",
    gat_portfolio: "GAT组合投资",
    deeparies_portfolio: "DeepAries组合投资",
  }[mode] || mode;
}

function marketLabel(market) {
  return {
    us_stock: "美股",
    a_stock: "A股",
  }[market] || market;
}

function tryMarkdown(text) {
  if (!text) return "";
  try {
    return marked.parse(text);
  } catch {
    return text;
  }
}

async function api(method, path, body) {
  const options = {
    method,
    headers: { "Content-Type": "application/json" },
  };
  if (body !== undefined) {
    options.body = JSON.stringify(body);
  }

  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(err.detail || response.statusText);
  }
  return response.json();
}

createApp({
  setup() {
    const currentPage = ref("dashboard");
    const sidebarCollapsed = ref(false);
    const navItems = [
      { path: "dashboard", label: "仪表盘", icon: "\u{1F4CA}" },
      { path: "deeparies", label: "DeepAries组合", icon: "\u{1F4C9}" },
      { path: "history", label: "历史任务", icon: "\u{1F4C1}" },
      { path: "settings", label: "系统设置", icon: "\u2699\uFE0F" },
    ];

    const stats = reactive({ total: 0, running: 0, completed: 0, failed: 0 });
    const recentTasks = ref([]);
    const localDataList = ref([]);
    const historyTasks = ref([]);

    const deepariesForm = reactive({
      start_date: "",
      trade_date: "",
      train_epochs: 1,
      use_gpu: true,
      model: "iTransformer",
    });
    const deepariesSelectedStocks = ref([]);
    const deepariesAvailableStocks = computed(() =>
      localDataList.value.filter((item) => item.market_type === "a_stock")
    );

    const monitorTaskId = ref("");
    const monitorTask = ref(null);
    let monitorTimer = null;

    const resultData = ref(null);
    const resultPortfolio = computed(() => {
      if (!resultData.value?.results) return null;
      const portfolio = resultData.value.results.find(
        (item) => item.result_type === "portfolio"
      );
      return portfolio?.data || null;
    });

    const settings = reactive({
      zhipu_api_key: "",
      openai_api_key: "",
      deepseek_api_key: "",
    });

    function clearMonitorTimer() {
      if (monitorTimer) {
        clearTimeout(monitorTimer);
        monitorTimer = null;
      }
    }

    async function loadDashboard() {
      try {
        Object.assign(stats, await api("GET", "/system/stats"));
        recentTasks.value = await api("GET", "/tasks?limit=10");
      } catch (error) {
        console.error(error);
      }
    }

    async function loadLocalData() {
      try {
        localDataList.value = await api("GET", "/system/local-data");
      } catch (error) {
        console.error(error);
      }
    }

    async function loadHistory() {
      try {
        historyTasks.value = await api("GET", "/tasks?limit=100");
      } catch (error) {
        console.error(error);
      }
    }

    async function loadSettings() {
      try {
        const data = await api("GET", "/config/api-keys");
        settings.zhipu_api_key = data.zhipu_api_key || "";
        settings.openai_api_key = data.openai_api_key || "";
        settings.deepseek_api_key = data.deepseek_api_key || "";
      } catch (error) {
        console.error(error);
      }
    }

    async function saveSettings() {
      try {
        await api("PUT", "/config/api-keys", settings);
        alert("设置已保存");
      } catch (error) {
        alert(error.message);
      }
    }

    function navigate(page) {
      currentPage.value = page;
      if (page === "dashboard") loadDashboard();
      if (page === "deeparies") loadLocalData();
      if (page === "history") loadHistory();
      if (page === "settings") loadSettings();
    }

    function openDeepAriesFromDashboard() {
      navigate("deeparies");
    }

    function toggleDeepAriesStock(ticker) {
      const index = deepariesSelectedStocks.value.indexOf(ticker);
      if (index >= 0) {
        deepariesSelectedStocks.value.splice(index, 1);
      } else {
        deepariesSelectedStocks.value.push(ticker);
      }
    }

    async function submitDeepAriesPortfolio() {
      if (deepariesSelectedStocks.value.length < 2) {
        alert("至少选择 2 只 A 股");
        return;
      }
      if (!deepariesForm.start_date || !deepariesForm.trade_date) {
        alert("请选择起始日期和决策日期");
        return;
      }

      try {
        const response = await api("POST", "/tasks", {
          mode: "deeparies_portfolio",
          tickers: deepariesSelectedStocks.value,
          start_date: deepariesForm.start_date,
          end_date: deepariesForm.trade_date,
          trade_date: deepariesForm.trade_date,
          config: {
            deeparies_model: deepariesForm.model,
            deeparies_train_epochs: Number(deepariesForm.train_epochs || 1),
            deeparies_use_gpu: !!deepariesForm.use_gpu,
            deeparies_force_download: true,
            use_local_data: false,
            online_tools: true,
          },
        });
        openMonitor(response.task_id);
      } catch (error) {
        alert(`任务创建失败: ${error.message}`);
      }
    }

    async function refreshMonitor() {
      if (!monitorTaskId.value) return;
      try {
        const task = await api("GET", `/tasks/${monitorTaskId.value}`);
        monitorTask.value = task;
        if (task.status === "completed") {
          clearMonitorTimer();
          await loadTaskResult(monitorTaskId.value);
        } else if (task.status === "failed" || task.status === "cancelled") {
          clearMonitorTimer();
        } else {
          clearMonitorTimer();
          monitorTimer = setTimeout(refreshMonitor, 2000);
        }
      } catch (error) {
        clearMonitorTimer();
        console.error(error);
      }
    }

    function openMonitor(taskId) {
      monitorTaskId.value = taskId;
      monitorTask.value = null;
      currentPage.value = "monitor";
      clearMonitorTimer();
      refreshMonitor();
    }

    async function loadTaskResult(taskId) {
      try {
        resultData.value = await api("GET", `/results/${taskId}`);
        currentPage.value = "result";
      } catch (error) {
        alert(`结果加载失败: ${error.message}`);
      }
    }

    async function viewTask(taskId) {
      try {
        const task = await api("GET", `/tasks/${taskId}`);
        if (task.status === "completed") {
          await loadTaskResult(taskId);
        } else {
          openMonitor(taskId);
        }
      } catch (error) {
        alert(error.message);
      }
    }

    onMounted(() => {
      loadDashboard();
      loadLocalData();
    });

    onUnmounted(() => {
      clearMonitorTimer();
    });

    return {
      todayStr,
      currentPage,
      sidebarCollapsed,
      navItems,
      stats,
      recentTasks,
      localDataList,
      historyTasks,
      deepariesForm,
      deepariesSelectedStocks,
      deepariesAvailableStocks,
      monitorTaskId,
      monitorTask,
      resultData,
      resultPortfolio,
      settings,
      navigate,
      openDeepAriesFromDashboard,
      toggleDeepAriesStock,
      submitDeepAriesPortfolio,
      refreshMonitor,
      openMonitor,
      loadTaskResult,
      viewTask,
      saveSettings,
      statusLabel,
      modeLabel,
      marketLabel,
      tryMarkdown,
    };
  },
}).mount("#app");
