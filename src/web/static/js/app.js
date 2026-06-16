/**
 * TradingAgents Web - Vue 3 SPA
 * VoltAgent Design System
 */

const { createApp, ref, reactive, computed, onMounted, onUnmounted, watch, nextTick } = Vue;
const API_BASE = '/api';
const WS_BASE = `ws://${location.host}/ws`;
const todayStr = new Date().toISOString().slice(0, 10);

const PROVIDER_PRESETS = {
  zhipu:    { name:'智谱 AI',   backend_url:'https://open.bigmodel.cn/api/paas/v4/', deep_models:['glm-5.1','glm-5','glm-4.7','glm-4.6','glm-4.5'], quick_models:['glm-5-turbo','glm-4.6','glm-4.5'], default_deep:'glm-4.5', default_quick:'glm-4.5', built_in:true },
  qwen:     { name:'通义千问', backend_url:'https://dashscope.aliyuncs.com/compatible-mode/v1', deep_models:['qwen3.6-plus','qwen3.6-max-preview'], quick_models:['qwen3.6-flash'], default_deep:'qwen3.6-plus', default_quick:'qwen3.6-flash', built_in:true },
  deepseek: { name:'DeepSeek', backend_url:'https://api.deepseek.com/v1', deep_models:['deepseek-chat','deepseek-reasoner'], quick_models:['deepseek-chat'], default_deep:'deepseek-chat', default_quick:'deepseek-chat', built_in:true },
  moonshot: { name:'月之暗面 (Kimi)', backend_url:'https://api.moonshot.cn/v1', deep_models:['kimi-k2.6','kimi-k2.5'], quick_models:['moonshot-v1-8k','moonshot-v1-32k','moonshot-v1-128k'], default_deep:'kimi-k2.6', default_quick:'moonshot-v1-8k', built_in:true },
  minimax:  { name:'MiniMax', backend_url:'https://api.minimax.chat/v1', deep_models:['MiniMax-M2.7','MiniMax-M2.5'], quick_models:['MiniMax-M2.7-highspeed','MiniMax-M2.5-highspeed'], default_deep:'MiniMax-M2.7', default_quick:'MiniMax-M2.7-highspeed', built_in:true },
  openai:   { name:'OpenAI',    backend_url:'https://api.openai.com/v1', deep_models:['gpt-4o','gpt-4-turbo','o1','o3-mini'], quick_models:['gpt-4o-mini','gpt-3.5-turbo'], default_deep:'gpt-4o', default_quick:'gpt-4o-mini', built_in:true },
  anthropic:{ name:'Anthropic', backend_url:'', deep_models:['claude-sonnet-4-20250514','claude-opus-4-20250514'], quick_models:['claude-haiku-4-20250514'], default_deep:'claude-sonnet-4-20250514', default_quick:'claude-haiku-4-20250514', built_in:false },
  ollama:   { name:'Ollama (本地)', backend_url:'http://localhost:11434/v1', deep_models:['qwen2.5:14b','llama3.1:70b'], quick_models:['qwen2.5:7b','llama3.1:8b'], default_deep:'qwen2.5:14b', default_quick:'qwen2.5:7b', built_in:false },
};

function depthToMonths(depth) {
  const n = Number(depth || 1);
  if (n >= 5) return 6;
  if (n >= 3) return 3;
  return 1;
}

function formatTime(ts) { return ts ? ts.replace('T',' ').substring(0,19) : '-'; }
function statusLabel(s) { return {pending:'等待中',running:'运行中',paused:'已暂停',completed:'已完成',failed:'失败',cancelled:'已取消'}[s]||s; }
function modeLabel(m)   { return {single_stock:'单股票',serial_multi:'多股票并行',comparative:'多股票对比',portfolio:'组合投资',gat_portfolio:'GAT组合投资',deeparies_portfolio:'DeepAries组合投资'}[m]||m; }
function tryMarkdown(text) { if(!text) return ''; try { return marked.parse(text); } catch { return text; } }
function tryTradingPlanMarkdown(text) {
  if(!text) return '';
  try {
    const formatted = String(text)
      .replace(/\r\n/g, '\n')
      .replace(/([^\n])\n(【)/g, '$1\n\n$2')
      .replace(/(】)\s*(\n?)(?!\n)/g, '$1\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
    return marked.parse(formatted, { gfm: true, breaks: true });
  } catch {
    return text;
  }
}

async function api(method, path, body) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(`${API_BASE}${path}`, opts);
  if (!res.ok) { const e = await res.json().catch(()=>({detail:res.statusText})); throw new Error(e.detail||res.statusText); }
  return res.json();
}

const app = createApp({
  setup() {
    // --- Navigation ---
    const currentPage = ref('dashboard');
    const sidebarCollapsed = ref(false);
    const navItems = [
      { path:'dashboard', label:'仪表盘', icon:'\u{1F4CA}' },
      { path:'single-stock', label:'单股票分析', icon:'\u{1F4C8}' },
      { path:'multi-stock', label:'多股票分析', icon:'\u{1F4C9}' },
      { path:'backtest', label:'回测分析', icon:'\u{1F504}' },
      { path:'history', label:'历史任务', icon:'\u{1F4C1}' },
      { path:'kline', label:'日K线', icon:'\u{1F4C6}' },
      { path:'settings', label:'系统设置', icon:'\u2699\uFE0F' },
    ];
    function navigate(p) { currentPage.value=p; if(p==='dashboard')loadDashboard(); if(p==='history')loadHistory(); if(p==='settings')loadSettings(); if(p==='backtest')loadBacktestTasks(); if(p==='kline')loadKlinePresets(); }

    // --- Dashboard ---
    const stats = reactive({total:0,running:0,completed:0,failed:0,today:0});
    const recentTasks = ref([]);
    async function loadDashboard() { try { Object.assign(stats, await api('GET','/system/stats')); recentTasks.value=await api('GET','/tasks?limit=10'); } catch{} }

    // --- Local Data ---
    const localDataList = ref([]);
    const marketFilter = ref('all'); // 'all' | 'us_stock' | 'a_stock'
    const filteredLocalDataList = computed(() => {
      if (marketFilter.value === 'all') return localDataList.value;
      return localDataList.value.filter(d => d.market_type === marketFilter.value);
    });
    async function loadLocalData() { try { localDataList.value = await api('GET','/system/local-data'); } catch{} }
    function marketLabel(m) { return {us_stock:'美股',a_stock:'A股'}[m]||m; }
    function extractTickerFromFile(filename) {
      const name = filename.replace(/\.csv$/i,'').replace(/_sample$/i,'');
      const m = name.match(/^(.+?)_(sh|sz)_(\d{6})$/i);
      if (m) return `${m[3]}.${m[2].toLowerCase()}`;
      return name.toUpperCase();
    }

    // --- Single Stock Analysis ---
    const analystOptions = [{value:'market',label:'市场分析师'},{value:'social',label:'社交媒体分析师'},{value:'news',label:'新闻分析师'},{value:'fundamentals',label:'基本面分析师'}];
    const depthOptions = [{value:1,label:'浅度（1个月）'},{value:3,label:'中度（3个月）'},{value:5,label:'深度（6个月）'}];
    const singleForm = reactive({
      selected_file: '',
      start_date: '',
      end_date: '',
      trade_date: '',
      analysts: ['market','social','news','fundamentals'],
      depth: 1,
      llm_provider: 'zhipu',
      api_key: '',
      deep_think_llm: 'glm-4.5',
      quick_think_llm: 'glm-4.5-air',
    });

    const singleFileInfo = ref(null);
    const singleFileInput = ref(null);

    async function onFileChange() {
      if (!singleForm.selected_file) { singleFileInfo.value = null; return; }
      try {
        const info = await api('GET', `/system/local-data-file/${encodeURIComponent(singleForm.selected_file)}/dates`);
        singleFileInfo.value = info;
        if (info.available) {
          singleForm.end_date = info.date_range.end;
          const end = new Date(info.date_range.end);
          const start = new Date(end);
          start.setMonth(start.getMonth() - depthToMonths(singleForm.depth));
          const infoStart = new Date(info.date_range.start);
          singleForm.start_date = start < infoStart ? info.date_range.start : start.toISOString().slice(0,10);
          singleForm.trade_date = singleForm.end_date;
        }
      } catch { singleFileInfo.value = null; }
    }

    async function onFileUpload(ev) {
      const file = ev.target.files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file);
      try {
        const res = await fetch(`${API_BASE}/system/local-data/upload`, { method:'POST', body:fd });
        const info = await res.json();
        if (info.error) { alert('Upload failed: '+info.error); return; }
        await loadLocalData();
        singleForm.selected_file = file.name;
        await onFileChange();
      } catch(e) { alert('Upload failed: '+e.message); }
    }

    watch([() => singleForm.start_date, () => singleForm.end_date], ([s, e]) => {
      // trade_date 自动跟随 end_date
      if (e) singleForm.trade_date = e;
    });

    watch(() => singleForm.depth, () => {
      if (!singleFileInfo.value?.available || !singleForm.end_date) return;
      const end = new Date(singleForm.end_date);
      const start = new Date(end);
      start.setMonth(start.getMonth() - depthToMonths(singleForm.depth));
      const infoStart = new Date(singleFileInfo.value.date_range.start);
      singleForm.start_date = start < infoStart ? singleFileInfo.value.date_range.start : start.toISOString().slice(0,10);
    });

    const singleDeepModels = computed(() => PROVIDER_PRESETS[singleForm.llm_provider]?.deep_models||[]);
    const singleQuickModels = computed(() => PROVIDER_PRESETS[singleForm.llm_provider]?.quick_models||[]);
    const singleProviderBuiltIn = computed(() => PROVIDER_PRESETS[singleForm.llm_provider]?.built_in||false);
    function onProviderChange() {
      const p = PROVIDER_PRESETS[singleForm.llm_provider];
      if(p){ singleForm.deep_think_llm=p.default_deep; singleForm.quick_think_llm=p.default_quick; if(p.built_in)singleForm.api_key=''; }
    }

    async function submitSingleStock() {
      if (!singleFileInfo.value?.available) { alert('Please select a CSV file first'); return; }
      if (!singleForm.start_date || !singleForm.end_date) { alert('请选择起始和结束日期'); return; }
      singleForm.trade_date = singleForm.end_date; // trade_date 自动等于结束日期
      const ticker = extractTickerFromFile(singleForm.selected_file);
      try {
        const config = {
          llm_provider: singleForm.llm_provider,
          deep_think_llm: singleForm.deep_think_llm,
          quick_think_llm: singleForm.quick_think_llm,
          backend_url: PROVIDER_PRESETS[singleForm.llm_provider]?.backend_url||'',
          max_debate_rounds: singleForm.depth,
          max_risk_discuss_rounds: Math.max(1, singleForm.depth-1),
          selected_analysts: singleForm.analysts,
          use_local_data: true,
          online_tools: false,
          local_csv_path: singleFileInfo.value.file_path,
        };
        if (singleForm.api_key) config.api_key = singleForm.api_key;
        const res = await api('POST','/tasks',{
          mode: 'single_stock',
          tickers: [ticker],
          trade_date: singleForm.trade_date,
          start_date: singleForm.start_date,
          end_date: singleForm.end_date,
          config,
        });
        openMonitor(res.task_id);
      } catch(e) { alert('Task creation failed: '+e.message); }
    }

    // --- Multi Stock Analysis ---
    const multiAnalysisMode = ref('parallel'); // 'parallel' | 'comparative' | 'gat_predict' | 'deeparies_portfolio'
    const multiForm = reactive({
      stocks: [{ ticker: '', file: '', start_date: '', end_date: '', min_date: '', max_date: '' }],
      llm_provider: 'zhipu',
      api_key: '',
      deep_think_llm: 'glm-4.5',
      quick_think_llm: 'glm-4.5-air',
      depth: 1,
    });
    const multiDeepModels = computed(() => PROVIDER_PRESETS[multiForm.llm_provider]?.deep_models||[]);
    const multiProviderBuiltIn = computed(() => PROVIDER_PRESETS[multiForm.llm_provider]?.built_in||false);
    const multiQuickModels = computed(() => PROVIDER_PRESETS[multiForm.llm_provider]?.quick_models||[]);
    function onMultiProviderChange() { const p=PROVIDER_PRESETS[multiForm.llm_provider]; if(p){ multiForm.deep_think_llm=p.default_deep; multiForm.quick_think_llm=p.default_quick; if(p.built_in)multiForm.api_key=''; } }
    function addMultiStock() { multiForm.stocks.push({ ticker:'', file:'', start_date:'', end_date:'', min_date:'', max_date:'' }); }
    function removeMultiStock(idx) { if(multiForm.stocks.length>1) multiForm.stocks.splice(idx,1); }
    async function onMultiStockFileChange(idx) {
      const stock = multiForm.stocks[idx];
      if(!stock.file) return;
      try {
        const d = await api('GET',`/system/local-data-file/${encodeURIComponent(stock.file)}/dates`);
        const dates = d.available_dates || d.dates;
        if(dates && dates.length>0) {
          stock.min_date = dates[0];
          stock.max_date = dates[dates.length-1];
          stock.end_date = dates[dates.length-1];
          const si = Math.max(0, dates.length-90);
          stock.start_date = dates[si];
          if(!stock.ticker) {
            stock.ticker = extractTickerFromFile(stock.file);
          }
        }
      } catch(e) { console.error('Failed to load file dates:', e); }
    }

    async function submitMultiStock() {
      // 验证
      for(let i=0;i<multiForm.stocks.length;i++) {
        const s = multiForm.stocks[i];
        if(!s.ticker.trim()) { alert(`第 ${i+1} 行缺少股票代码`); return; }
        if(!s.end_date) { alert(`第 ${i+1} 行缺少结束日期`); return; }
        if(s.min_date && s.end_date < s.min_date) { alert(`第 ${i+1} 行结束日期早于数据范围 (${s.min_date})`); return; }
        if(s.max_date && s.end_date > s.max_date) { alert(`第 ${i+1} 行结束日期超出数据范围 (${s.max_date})`); return; }
        if(s.min_date && s.start_date && s.start_date < s.min_date) { alert(`第 ${i+1} 行起始日期早于数据范围 (${s.min_date})`); return; }
      }
      // 构建请求
      const ticker_configs = multiForm.stocks.map(s => ({
        ticker: s.ticker.trim().toUpperCase(),
        trade_date: s.end_date,
        start_date: s.start_date || s.end_date,
        end_date: s.end_date,
        file: s.file || undefined,
      }));
      try {
        const config = {
          llm_provider: multiForm.llm_provider,
          deep_think_llm: multiForm.deep_think_llm,
          quick_think_llm: multiForm.quick_think_llm,
          backend_url: PROVIDER_PRESETS[multiForm.llm_provider]?.backend_url||'',
          max_debate_rounds: multiForm.depth,
          max_risk_discuss_rounds: Math.max(1,multiForm.depth-1),
          use_local_data: true, online_tools: false,
        };
        if (multiForm.api_key) config.api_key = multiForm.api_key;
        const res = await api('POST','/tasks',{
          mode: 'serial_multi',
          ticker_configs,
          tickers: ticker_configs.map(t=>t.ticker),
          trade_date: ticker_configs[0].trade_date,
          config,
        });
        openMonitor(res.task_id);
      } catch(e) { alert('创建任务失败: '+e.message); }
    }

    // Comparative / Portfolio form
    const compForm = reactive({
      tickers_text: '',
      trade_date: '',
      start_date: '',
      llm_provider: 'zhipu',
      api_key: '',
      deep_think_llm: 'glm-4.5',
      quick_think_llm: 'glm-4.5-air',
      depth: 1,
      rounds: 5,
      max_cross_debate_rounds: 1,
      portfolio_risk_tolerance: 'moderate',
    });
    const portfolioSelectedStocks = ref([]);
    function togglePortfolioStock(s) {
      const t = s.ticker || extractTickerFromFile(s.file);
      const idx = portfolioSelectedStocks.value.indexOf(t);
      if (idx >= 0) portfolioSelectedStocks.value.splice(idx, 1);
      else portfolioSelectedStocks.value.push(t);
    }
    const compDeepModels = computed(() => PROVIDER_PRESETS[compForm.llm_provider]?.deep_models||[]);
    const compQuickModels = computed(() => PROVIDER_PRESETS[compForm.llm_provider]?.quick_models||[]);
    const compProviderBuiltIn = computed(() => PROVIDER_PRESETS[compForm.llm_provider]?.built_in||false);
    function onCompProviderChange() { const p=PROVIDER_PRESETS[compForm.llm_provider]; if(p){compForm.deep_think_llm=p.default_deep;compForm.quick_think_llm=p.default_quick;if(p.built_in)compForm.api_key='';} }

    async function submitComparative() {
      const tickers = compForm.tickers_text.split(/[,，\s]+/).map(t=>t.trim().toUpperCase()).filter(Boolean);
      if(tickers.length<2){alert('对比分析至少需要 2 只股票');return;}
      if(!compForm.trade_date){alert('请选择分析日期');return;}
      try {
        const config = {
          llm_provider: compForm.llm_provider,
          deep_think_llm: compForm.deep_think_llm,
          quick_think_llm: compForm.quick_think_llm,
          backend_url: PROVIDER_PRESETS[compForm.llm_provider]?.backend_url||'',
          max_debate_rounds: compForm.depth,
          max_risk_discuss_rounds: Math.max(1,compForm.depth-1),
          max_cross_debate_rounds: compForm.max_cross_debate_rounds,
          portfolio_risk_tolerance: compForm.portfolio_risk_tolerance,
          use_local_data: true, online_tools: false,
        };
        if(compForm.api_key) config.api_key = compForm.api_key;
        const res = await api('POST','/tasks',{
          mode: 'comparative',
          tickers,
          trade_date: compForm.trade_date,
          config,
        });
        openMonitor(res.task_id);
      } catch(e) { alert('创建任务失败: '+e.message); }
    }

    async function submitPortfolio() {
      const tickers = portfolioSelectedStocks.value;
      if(tickers.length<2){alert('组合投资分析至少需要 2 只 A 股');return;}
      if(!compForm.start_date){alert('请选择数据起始日期');return;}
      if(!compForm.trade_date){alert('请选择数据结束日期');return;}
      try {
        const config = {
          llm_provider: compForm.llm_provider,
          deep_think_llm: compForm.deep_think_llm,
          quick_think_llm: compForm.quick_think_llm,
          backend_url: PROVIDER_PRESETS[compForm.llm_provider]?.backend_url||'',
          max_debate_rounds: compForm.depth,
          max_risk_discuss_rounds: Math.max(1,compForm.depth-1),
          use_local_data: true, online_tools: false,
        };
        if(compForm.api_key) config.api_key = compForm.api_key;
        const res = await api('POST','/tasks',{
          mode: 'portfolio',
          tickers,
          start_date: compForm.start_date,
          end_date: compForm.trade_date,
          trade_date: compForm.trade_date,
          config,
        });
        openMonitor(res.task_id);
      } catch(e) { alert('创建任务失败: '+e.message); }
    }

    // --- DeepAries Portfolio ---
    const deepariesForm = reactive({
      start_date: '',
      trade_date: '',
      train_epochs: 1,
      use_gpu: true,
      model: 'iTransformer',
    });
    const deepariesSelectedStocks = ref([]);
    const deepariesAvailableStocks = computed(() =>
      filteredLocalDataList.value.filter(x => x.market_type === 'a_stock')
    );
    function toggleDeepAriesStock(ticker) {
      const idx = deepariesSelectedStocks.value.indexOf(ticker);
      if (idx >= 0) deepariesSelectedStocks.value.splice(idx, 1);
      else deepariesSelectedStocks.value.push(ticker);
    }
    async function submitDeepAriesPortfolio() {
      if (deepariesSelectedStocks.value.length < 2) { alert('至少选择 2 只 A 股'); return; }
      if (!deepariesForm.start_date || !deepariesForm.trade_date) { alert('请选择起始日期和决策日期'); return; }
      try {
        const res = await api('POST', '/tasks', {
          mode: 'deeparies_portfolio',
          tickers: deepariesSelectedStocks.value,
          start_date: deepariesForm.start_date,
          end_date: deepariesForm.trade_date,
          trade_date: deepariesForm.trade_date,
          config: {
            deeparies_model: deepariesForm.model,
            deeparies_train_epochs: Number(deepariesForm.train_epochs || 1),
            deeparies_use_gpu: !!deepariesForm.use_gpu,
            deeparies_force_download: false,
            use_local_data: true,
            online_tools: false,
          },
        });
        openMonitor(res.task_id);
      } catch(e) { alert('创建 DeepAries 任务失败: ' + e.message); }
    }

    // --- GAT Portfolio ---
    const gatForm = reactive({
      start_date: '',
      trade_date: '',
      llm_provider: 'zhipu',
      api_key: '',
      deep_think_llm: 'glm-4.5',
      depth: 1,
      rounds: 5,
    });
    const gatModelStatus = reactive({ loaded:false, model_exists:false, trained_at:null });
    const gatSelectedStocks = ref([]);
    const gatAvailableStocks = computed(() => filteredLocalDataList.value.filter(x => x.market_type === 'a_stock'));
    const gatDeepModels = computed(() => PROVIDER_PRESETS[gatForm.llm_provider]?.deep_models||[]);
    const gatProviderBuiltIn = computed(() => PROVIDER_PRESETS[gatForm.llm_provider]?.built_in||false);
    function onGATProviderChange() {
      const p = PROVIDER_PRESETS[gatForm.llm_provider];
      if (p) {
        gatForm.deep_think_llm = p.default_deep;
        if (p.built_in) gatForm.api_key = '';
      }
    }
    function toggleGATStock(ticker) {
      const idx = gatSelectedStocks.value.indexOf(ticker);
      if (idx >= 0) gatSelectedStocks.value.splice(idx, 1);
      else gatSelectedStocks.value.push(ticker);
    }
    async function loadGATModelStatus() {
      try {
        const status = await api('GET', '/gat-model/status');
        Object.assign(gatModelStatus, status || {});
      } catch(e) {
        console.error('loadGATModelStatus failed', e);
      }
    }
    async function submitGATPortfolio() {
      if(gatSelectedStocks.value.length < 2){ alert('至少选 2 只 A 股'); return; }
      if(!gatForm.start_date || !gatForm.trade_date){ alert('请选择日期'); return; }
      if(!gatModelStatus.loaded){ alert('GAT 模型未就绪'); return; }
      try {
        const config = {
          llm_provider: gatForm.llm_provider,
          deep_think_llm: gatForm.deep_think_llm,
          quick_think_llm: gatForm.deep_think_llm,
          backend_url: PROVIDER_PRESETS[gatForm.llm_provider]?.backend_url || '',
          analysis_depth: gatForm.depth,
          max_debate_rounds: gatForm.rounds,
          max_risk_discuss_rounds: Math.max(1, gatForm.depth - 1),
          use_local_data: true,
          online_tools: false,
        };
        if(gatForm.api_key) config.api_key = gatForm.api_key;
        const res = await api('POST','/tasks',{
          mode: 'gat_portfolio',
          tickers: gatSelectedStocks.value,
          start_date: gatForm.start_date,
          end_date: gatForm.trade_date,
          trade_date: gatForm.trade_date,
          config,
        });
        openMonitor(res.task_id);
      } catch(e) { alert('创建 GAT 任务失败: '+e.message); }
    }
    const monitorTaskId = ref(null);
    const monitorTask = ref(null);
    const monitorLogs = ref([]);
    let ws = null;
    const logContainer = ref(null);
    const progressPercent = computed(() => {
      if(!monitorTask.value) return 0;
      const p=monitorTask.value.progress||{};
      if(p.total>0) return Math.round((p.completed/p.total)*100);
      if(monitorTask.value.status==='completed') return 100;
      if(monitorTask.value.status==='running') return 50;
      return 0;
    });
    const progressText = computed(() => {
      if(!monitorTask.value) return '';
      const p=monitorTask.value.progress||{};
      if(p.current_ticker) return `正在分析: ${p.current_ticker}`;
      const s=monitorTask.value.status;
      if(s==='completed') return '分析完成';
      if(s==='failed') return '分析失败';
      if(s==='cancelled') return '已取消';
      return '等待中...';
    });

    let wsPingInterval = null;
    function openMonitor(id) { currentPage.value='monitor'; monitorTaskId.value=id; monitorTask.value=null; monitorLogs.value=[]; resultData.value=null; connectWS(id); pollTaskStatus(id); }
    function connectWS(id) {
      if(ws){ws.close();ws=null;}
      if(wsPingInterval){clearInterval(wsPingInterval);wsPingInterval=null;}
      ws=new WebSocket(`${WS_BASE}/tasks/${id}`);
      ws.onopen=()=>{addLog('info','WebSocket 已连接'); wsPingInterval=setInterval(()=>{if(ws&&ws.readyState===1)ws.send('ping');},30000);};
      ws.onmessage=ev=>{const d=JSON.parse(ev.data); if(d.type!=='pong')handleWSMsg(d);};
      ws.onclose=()=>{if(wsPingInterval){clearInterval(wsPingInterval);wsPingInterval=null;} addLog('info','WebSocket 已断开');};
      ws.onerror=()=>addLog('error','连接错误');
    }
    let lastStatus = ref('');
    function handleWSMsg(d) {
      switch(d.type){
        case 'task_status':
          monitorTask.value={...monitorTask.value,...d,progress:d.progress||{}};
          if(d.status && d.status !== lastStatus.value) {
            lastStatus.value = d.status;
            addLog('info',`状态变更: ${statusLabel(d.status)}`);
          }
          break;
        case 'init': addLog('success',`初始化 - ${d.ticker||''}`); break;
        case 'agent_start': addLog('success',`>> ${d.agent||d.phase||'Agent'} ${d.ticker?'('+d.ticker+')':''}`); break;
        case 'agent_complete': addLog('success',`<< ${d.agent||d.phase||'Agent'} 完成 ${d.message?'- '+d.message.substring(0,80):''}`); break;
        case 'analysis_complete': addLog('success',`${d.ticker} 完成, 信号: ${d.signal||'N/A'}`); break;
        case 'phase_start': addLog('success',`[开始] ${d.message||d.phase||''}`); break;
        case 'phase_complete':
          addLog('success',`[完成] ${d.message||d.phase||''}`);
          // 每轮完成后加载中间结果（不跳转页面）
          if(d.phase && d.phase.startsWith('round_') && monitorTaskId.value) {
            loadIntermediateResult(monitorTaskId.value);
          }
          break;
        case 'round_complete':
          addLog('success',`[轮次完成] ${d.message || ('第 ' + d.round + ' 轮完成')}`);
          break;
        case 'task_error': addLog('error',`错误: ${d.error}`); break;
        case 'task_complete':
          addLog('success', d.message || '分析完成!');
          if(monitorTaskId.value) setTimeout(()=>loadTaskResult(monitorTaskId.value), 1500);
          break;
        case 'done': addLog('success','分析完成!'); loadTaskResult(monitorTaskId.value); break;
        default: addLog('info', d.message || JSON.stringify(d).substring(0,200));
      }
    }
    function addLog(type,msg) {
      monitorLogs.value.push({type,message:msg,time:new Date().toLocaleTimeString('en-US',{hour12:false})});
      if(monitorLogs.value.length>500) monitorLogs.value=monitorLogs.value.slice(-300);
      nextTick(()=>{if(logContainer.value)logContainer.value.scrollTop=logContainer.value.scrollHeight;});
    }
    async function pollTaskStatus(id) {
      try {
        const t=await api('GET',`/tasks/${id}`);
        const prevStatus = monitorTask.value?.status;
        monitorTask.value={...t,progress:t.progress||{}};
        if(t.status==='running'||t.status==='pending') {
          if(t.status !== prevStatus) addLog('info',`状态变更: ${statusLabel(t.status)}`);
          setTimeout(()=>pollTaskStatus(id),3000);
        }
        else if(t.status==='completed'){ addLog('success','分析完成，正在加载结果...'); loadTaskResult(id); }
        else if(t.status==='failed') addLog('error',`失败: ${t.error_message||'未知'}`);
      } catch(e){ addLog('error','查询失败: '+e.message); }
    }
    async function cancelMonitorTask() { if(!confirm('确定取消?'))return; try{await api('POST',`/tasks/${monitorTaskId.value}/cancel`);addLog('warning','取消请求已发送');}catch(e){alert(e.message);} }
    function refreshMonitor() { if(monitorTaskId.value){pollTaskStatus(monitorTaskId.value);addLog('info','已刷新');} }

    // --- Results ---
    const resultTaskId = ref(null);
    const resultData = ref(null);
    const portfolioSelectedStrategy = ref('');
    const activeReportTab = ref(0);
    const reportTabs = [{label:'分析师报告',key:'analyst_report'},{label:'辩论记录',key:'debate'},{label:'交易决策',key:'decision'},{label:'风控报告',key:'risk'}];
    const activeReportContent = computed(() => {
      if(!resultData.value?.results) return '';
      const r=resultData.value.results[0]; if(!r?.data) return '';
      const d=r.data, tab=reportTabs[activeReportTab.value]; let c='';
      if(tab.key==='analyst_report') {
        const parts = [];
        const sections = [
          {key:'market_report', title:'市场分析师报告'},
          {key:'sentiment_report', title:'社交媒体分析师报告'},
          {key:'news_report', title:'新闻分析师报告'},
          {key:'fundamentals_report', title:'基本面分析师报告'},
        ];
        for(const s of sections) {
          const val = d.final_state?.[s.key];
          if(val && typeof val === 'string' && val.trim()) {
            parts.push(`## ${s.title}\n\n${val}`);
          }
        }
        c = parts.length > 0 ? parts.join('\n\n---\n\n') : '暂无分析师报告数据';
      }
      else if(tab.key==='debate'){
        c='';
        // 只显示多空辩论观点，不显示裁判决策
        const debateState = d.final_state?.investment_debate_state;
        if(debateState) {
          if(debateState.bull_history) c += `### 看多方观点\n${debateState.bull_history}\n\n`;
          if(debateState.bear_history) c += `### 看空方观点\n${debateState.bear_history}\n\n`;
        }
        if(!c.trim()) c='暂无辩论记录';
      }
      else if(tab.key==='decision') {
        c=`## 交易信号: ${d.signal||'N/A'}\n\n`;
        if(d.final_state?.final_trade_decision) c+=`${d.final_state.final_trade_decision}\n\n`;
        else c+='暂无最终交易决策，请重新运行分析';
      }
      else if(tab.key==='risk') {
        c='';
        const riskState = d.final_state?.risk_debate_state;
        if(riskState) {
          if(riskState.risky_history) c+=`### 激进观点\n${riskState.risky_history}\n\n`;
          if(riskState.safe_history) c+=`### 保守观点\n${riskState.safe_history}\n\n`;
          if(riskState.neutral_history) c+=`### 中性观点\n${riskState.neutral_history}\n\n`;
        }
        if(!c.trim()) c = '暂无风控报告';
      }
      try{return marked.parse(c||'No data');}catch{return c||'No data';}
    });
    async function loadTaskResult(id) {
      try{
        resultTaskId.value=id;
        backtestData.value=null;
        activeReportTab.value=0;
        selectedMultiTicker.value=null;
        selectedMultiIdx.value=null;
        resultData.value=await api('GET',`/results/${id}`);
        const pf = (resultData.value?.results || []).find(r => r.result_type === 'portfolio' && r.data?.weight_scan);
        portfolioSelectedStrategy.value = pf?.data?.weight_scan?.selected_strategy || '';
        const firstItem = (resultData.value?.results || []).find(r => r.result_type === 'single_stock' && r.ticker);
        if (firstItem) {
          selectedMultiTicker.value = firstItem.ticker;
          selectedMultiIdx.value = 0;
        }
        currentPage.value='result';
        loadBacktestHistory(id);
      }catch(e){
        addLog('error','加载失败: '+e.message);
      }
    }
    async function loadIntermediateResult(id) { try{ resultTaskId.value=id; backtestData.value=null; resultData.value=await api('GET',`/results/${id}`); }catch(e){} }
    async function exportResult(fmt) { try{ const r=await fetch(`${API_BASE}/results/${resultTaskId.value}/export?format=${fmt}`); if(!r.ok)throw new Error('导出失败'); const b=await r.blob(),u=URL.createObjectURL(b),a=document.createElement('a'); a.href=u; const disp=r.headers.get('Content-Disposition')||''; const m=disp.match(/filename\*=UTF-8''(.+)$/i)||disp.match(/filename="?([^";\n]+)"?/); const ext={pdf:'pdf',word:'docx',excel:'xlsx'}[fmt]||fmt; a.download=m?decodeURIComponent(m[1]):`report.${ext}`; a.click(); URL.revokeObjectURL(u); }catch(e){alert('导出失败: '+e.message);} }

    // --- Backtest ---
    const backtestData = ref(null);
    const backtestLoading = ref(false);
    const backtestTasks = ref([]);
    const backtestSelectedTask = ref(null);
    const backtestSelectedTaskMeta = computed(() => backtestTasks.value.find(t => t.task_id === backtestSelectedTask.value) || null);
    const backtestTickerResults = ref([]);
    const backtestCompareTask = ref('');
    const BACKTEST_TASK_PAGE_SIZE = 50;
    const BACKTEST_HISTORY_PAGE_SIZE = 100;
    const HISTORY_TASK_PAGE_SIZE = 100;
    const backtestProvider = ref('zhipu');
    const backtestModel = ref('');
    const backtestApiKey = ref('');
    const backtestModels = computed(() => PROVIDER_PRESETS[backtestProvider.value]?.deep_models || []);
    const backtestProviderBuiltIn = computed(() => PROVIDER_PRESETS[backtestProvider.value]?.built_in || false);
    const isPortfolioBacktestTask = computed(() => ['portfolio','gat_portfolio','deeparies_portfolio'].includes(backtestSelectedTaskMeta.value?.task_type));
    const portfolioBacktestCandidates = computed(() =>
      backtestTasks.value.filter(t =>
        t.task_id !== backtestSelectedTask.value &&
        ['portfolio','gat_portfolio','deeparies_portfolio'].includes(t.task_type) &&
        t.status === 'completed'
      )
    );
    const portfolioBacktestLoading = ref(false);
    const portfolioBacktestData = ref(null);
    const backtestTasksLoading = ref(false);
    const backtestHistoryLoading = ref(false);
    const backtestTasksHasMore = ref(false);
    const allBacktestHistoryHasMore = ref(false);
    const backtestTasksOffset = ref(0);
    const allBacktestHistoryOffset = ref(0);
    const backtestTasksTotal = ref(0);
    const allBacktestHistoryTotal = ref(0);
    const portfolioBacktestRows = computed(() => {
      const strategies = portfolioBacktestData.value?.strategies || {};
      const ranking = portfolioBacktestData.value?.ranking || [];
      const rankMap = Object.fromEntries(ranking.map((item, idx) => [item.strategy, idx + 1]));
      const sources = portfolioBacktestData.value?.strategy_sources || {};
      return Object.entries(strategies)
        .map(([name, data]) => ({
          strategy: name,
          rank: rankMap[name] || '-',
          metrics: data.metrics || {},
          source: sources[name] || {},
        }))
        .sort((a, b) => {
          const ar = Number.isFinite(Number(a.rank)) ? Number(a.rank) : 999;
          const br = Number.isFinite(Number(b.rank)) ? Number(b.rank) : 999;
          return ar - br;
        });
    });
    function onBacktestProviderChange() {
      const p = PROVIDER_PRESETS[backtestProvider.value];
      if(p){ backtestModel.value = p.default_deep; if(p.built_in) backtestApiKey.value = ''; }
    }

    async function loadBacktestTasks() {
      backtestSelectedTask.value = null;
      backtestTickerResults.value = [];
      backtestData.value = null;
      backtestHistory.value = [];
      portfolioBacktestData.value = null;
      backtestCompareTask.value = '';
      await Promise.all([
        loadMoreBacktestTasks(true),
        loadMoreAllBacktestHistory(true),
      ]);
    }

    async function loadMoreBacktestTasks(reset = false) {
      if(backtestTasksLoading.value) return;
      backtestTasksLoading.value = true;
      try {
        const offset = reset ? 0 : backtestTasksOffset.value;
        if(reset) {
          try {
            const countRes = await api('GET', '/tasks/count?status=completed');
            backtestTasksTotal.value = countRes?.total || 0;
          } catch {
            backtestTasksTotal.value = 0;
          }
        }
        const rows = await api('GET', `/tasks?status=completed&limit=${BACKTEST_TASK_PAGE_SIZE}&offset=${offset}`);
        backtestTasks.value = reset ? rows : backtestTasks.value.concat(rows);
        backtestTasksOffset.value = offset + rows.length;
        if(backtestTasksTotal.value > 0) {
          backtestTasksHasMore.value = backtestTasks.value.length < backtestTasksTotal.value;
        } else {
          backtestTasksTotal.value = backtestTasks.value.length;
          backtestTasksHasMore.value = rows.length === BACKTEST_TASK_PAGE_SIZE;
        }
      } catch {
        if(reset) backtestTasks.value = [];
        if(reset) backtestTasksTotal.value = 0;
        backtestTasksHasMore.value = false;
      } finally {
        backtestTasksLoading.value = false;
      }
    }

    async function loadMoreAllBacktestHistory(reset = false) {
      if(backtestHistoryLoading.value) return;
      backtestHistoryLoading.value = true;
      try {
        const offset = reset ? 0 : allBacktestHistoryOffset.value;
        if(reset) {
          try {
            const countRes = await api('GET', '/backtest/history/count');
            allBacktestHistoryTotal.value = countRes?.total || 0;
          } catch {
            allBacktestHistoryTotal.value = 0;
          }
        }
        const rows = await api('GET', `/backtest/history?limit=${BACKTEST_HISTORY_PAGE_SIZE}&offset=${offset}`);
        allBacktestHistory.value = reset ? rows : allBacktestHistory.value.concat(rows);
        allBacktestHistoryOffset.value = offset + rows.length;
        if(allBacktestHistoryTotal.value > 0) {
          allBacktestHistoryHasMore.value = allBacktestHistory.value.length < allBacktestHistoryTotal.value;
        } else {
          allBacktestHistoryTotal.value = allBacktestHistory.value.length;
          allBacktestHistoryHasMore.value = rows.length === BACKTEST_HISTORY_PAGE_SIZE;
        }
      } catch {
        if(reset) allBacktestHistory.value = [];
        if(reset) allBacktestHistoryTotal.value = 0;
        allBacktestHistoryHasMore.value = false;
      } finally {
        backtestHistoryLoading.value = false;
      }
    }

    async function selectBacktestTask(taskId) {
      backtestSelectedTask.value = taskId;
      backtestTickerResults.value = [];
      backtestData.value = null;
      backtestHistory.value = [];
      try {
        const result = await api('GET', `/results/${taskId}`);
        const stocks = result.results.filter(r => r.result_type === 'single_stock' && r.ticker);
        backtestTickerResults.value = stocks.map(r => ({
          ticker: r.ticker,
          signal: r.data?.signal || '-',
          trade_date: r.data?.trade_date || result.trade_date,
          target_date: r.data?.target_prediction_date || r.data?.final_state?.target_prediction_date || '',
        }));
        // 加载回测历史
        loadBacktestHistory(taskId);
      } catch(e) { backtestTickerResults.value = []; }
    }

    const backtestHistory = ref([]);
    const allBacktestHistory = ref([]);

    async function loadBacktestHistory(taskId) {
      if(!taskId) return;
      try {
        backtestHistory.value = await api('GET', `/backtest/history/${taskId}`);
      } catch { backtestHistory.value = []; }
    }

    function viewBacktestHistory(item) {
      if(item.report) {
        backtestData.value = {
          can_backtest: true,
          ticker: item.ticker,
          report: item.report,
          metrics: item.metrics || {},
          trades: item.trades || [],
          start_price: item.metrics?.start_price || 0,
          end_price: item.metrics?.end_price || 0,
          trading_days: item.metrics?.trading_days || 0,
        };
      }
    }

    async function exportBacktestPdf(item) {
      try {
        const r = await fetch(`${API_BASE}/backtest/history/${item.backtest_id}/export-pdf`);
        if(!r.ok) throw new Error('PDF export failed');
        const b = await r.blob();
        const u = URL.createObjectURL(b);
        const a = document.createElement('a');
        a.href = u;
        const disp = r.headers.get('Content-Disposition') || '';
        const m = disp.match(/filename\*=UTF-8''(.+)$/i) || disp.match(/filename="?([^";\n]+)"?/);
        a.download = m ? decodeURIComponent(m[1]) : `backtest_${item.ticker}.pdf`;
        a.click();
        URL.revokeObjectURL(u);
      } catch(e) {
        alert('PDF export failed: ' + e.message);
      }
    }

    const backtestReportHtml = computed(() => {
      if(!backtestData.value?.report) return '';
      try { return marked.parse(backtestData.value.report); } catch { return backtestData.value.report; }
    });

    let backtestPollTimer = null;

    async function runBacktest(ticker) {
      const taskId = backtestSelectedTask.value || resultTaskId.value;
      if(!taskId || !ticker) return;

      // 停止上一次轮询
      if(backtestPollTimer) { clearTimeout(backtestPollTimer); backtestPollTimer = null; }

      backtestLoading.value = true;
      backtestData.value = null;
      try {
        // 1. 启动回测任务（POST，立即返回 job_id）
        const p = PROVIDER_PRESETS[backtestProvider.value];
        const model = backtestModel.value || p?.default_deep || '';
        let url = `${API_BASE}/backtest/${taskId}/ticker/${ticker}?provider=${backtestProvider.value}&model=${encodeURIComponent(model)}`;
        const startRes = await fetch(url, { method: 'POST' });
        if(!startRes.ok) { const e = await startRes.json().catch(()=>({detail:startRes.statusText})); throw new Error(e.detail||startRes.statusText); }
        const { job_id } = await startRes.json();

        // 2. 轮询任务状态
        function pollJob() {
          fetch(`${API_BASE}/backtest/job/${job_id}`)
            .then(r => r.json())
            .then(data => {
              if(data.status === 'completed') {
                backtestData.value = data;
                backtestLoading.value = false;
              } else if(data.status === 'failed') {
                backtestData.value = { can_backtest: false, ticker, message: '回测失败: ' + (data.error || '未知错误') };
                backtestLoading.value = false;
              } else {
                // 还在运行，3 秒后再查
                backtestPollTimer = setTimeout(pollJob, 3000);
              }
            })
            .catch(e => {
              backtestData.value = { can_backtest: false, ticker, message: '查询回测状态失败: ' + e.message };
              backtestLoading.value = false;
            });
        }
        pollJob();
      } catch(e) {
        backtestData.value = { can_backtest: false, ticker, message: '回测请求失败: ' + e.message };
        backtestLoading.value = false;
      }
    }

    async function runPortfolioWeightBacktest() {
        const primaryTaskId = backtestSelectedTask.value;
        if(!primaryTaskId) return;
        portfolioBacktestLoading.value = true;
        backtestData.value = null;
        portfolioBacktestData.value = null;
        try {
          const task_ids = [primaryTaskId];
          if(backtestCompareTask.value) task_ids.push(backtestCompareTask.value);
          portfolioBacktestData.value = await api('POST', '/backtest/portfolio/compare', { task_ids });
      } catch(e) {
        portfolioBacktestData.value = { can_backtest:false, message:'组合真实收益评估失败', reason:e.message };
      } finally {
        portfolioBacktestLoading.value = false;
      }
    }

    // --- Multi-stock result detail ---
    const selectedMultiTicker = ref(null);
    const multiSummaryData = computed(() => {
      if(!resultData.value?.results) return null;
      const sum = resultData.value.results.find(r => r.result_type === 'summary');
      return sum?.data || null;
    });
    const hasResultSection = computed(() => {
      if (!resultData.value || resultData.value.task_type === 'single_stock') return false;
      if (multiResultItems.value.length > 0) return true;
      if (portfolioOptData.value || portfolioData.value) return true;
      if (!multiSummaryData.value) return false;
      const total = multiSummaryData.value.total_tickers ?? multiSummaryData.value.total ?? 0;
      const successful = multiSummaryData.value.successful ?? 0;
      const failed = multiSummaryData.value.failed ?? Math.max(total - successful, 0);
      const errors = multiSummaryData.value.errors && Object.keys(multiSummaryData.value.errors).length > 0;
      return total > 0 || failed > 0 || errors;
    });
    const portfolioRoundIdx = ref(0);
    const portfolioSelectedRound = computed(() => {
      if(!portfolioOptData.value?.all_rounds?.length) return null;
      const rounds = portfolioOptData.value.all_rounds;
      const idx = Math.min(portfolioRoundIdx.value, rounds.length - 1);
      return rounds[idx];
    });
    const portfolioData = computed(() => {
      if(!resultData.value?.results) return null;
      const pf = resultData.value.results.find(r => r.result_type === 'portfolio');
      return pf?.data || null;
    });
    const portfolioOptData = computed(() => {
      if(!resultData.value?.results) return null;
      const pf = resultData.value.results.find(r => r.result_type === 'portfolio' && r.data?.final_weights);
      return pf?.data || null;
    });
    const portfolioWeightScan = computed(() => portfolioOptData.value?.weight_scan || null);
    const portfolioStrategyReports = computed(() => portfolioWeightScan.value?.strategy_reports || {});
    const portfolioStrategyRows = computed(() => {
      const reports = portfolioStrategyReports.value || {};
      const rows = Object.entries(reports).map(([name, report], idx) => ({
        name,
        label: report.label || name,
        params: report.params || {},
        weights: report.weights || {},
        pie_chart: report.pie_chart || '',
        summary_report: report.summary_report || '',
        stock_reports: report.stock_reports || {},
        signals: report.signals || {},
        analysis_summary: report.analysis_summary || report.summary || '',
        summary: report.summary || '',
        debate_summary: report.debate_summary || '',
        debate_history: report.debate_history || '',
        trading_plans: report.trading_plans || {},
        risk_report: report.risk_report || '',
        rank: idx + 1,
      }));
      return rows;
    });
    const portfolioSelectedStrategyRow = computed(() => {
      const rows = portfolioStrategyRows.value;
      if(!rows.length) return null;
      return rows.find(r => r.name === portfolioSelectedStrategy.value) || rows[0];
    });
    function portfolioStrategyLabel(row) {
      if(!row) return '-';
      if (row.params?.temperature !== undefined) {
        return `Temperature ${Number(row.params.temperature || 0).toFixed(2)}`;
      }
      return '';
    }
    function portfolioMethodMeta(data) {
      const method = data?.method || data?.report_method || '';
      if (method === 'GAT_pretrained') {
        return {
          label: 'GAT预训练权重 + LLM辩论 + 风控调整',
          flow: '分析流程：GAT特征提取 → 预训练模型推理 → 初始权重 → 多轮辩论 → 交易员方案 → 风控调整 → 最终权重',
        };
      }
      if (method === 'deeparies') {
        return {
          label: 'DeepAries RL动态再平衡',
          flow: '分析流程：时序建模 → 强化学习调仓 → 动态再平衡 → 最终权重',
        };
      }
      if (method === 'equal_weight') {
        return {
          label: '等权基线',
          flow: '分析流程：等权分配 → 真实收益评估',
        };
      }
      return {
        label: data?.method_label || '分析师增强权重 + LLM辩论 + 风控调整',
        flow: '分析流程：数据加载 → 四类分析师评分（市场已包含技术/alpha）→ 后端固定三档 temperature 候选权重 → 各候选辩论/交易员/风控 → 结果统一到回测分析页比较。',
      };
    }
    const multiResultItems = computed(() => {
      if(!resultData.value?.results) return [];
      let idx = 0;
      return resultData.value.results
        .filter(r => r.result_type === 'single_stock' && r.ticker)
        .map(r => ({ ticker: r.ticker, signal: r.data?.signal || '-', _idx: idx++, data: r.data }));
    });
    const selectedMultiIdx = ref(null);
    const multiSelectedResult = computed(() => {
      if(selectedMultiIdx.value === null || !resultData.value?.results) return null;
      const items = resultData.value.results.filter(r => r.result_type === 'single_stock' && r.ticker);
      return items[selectedMultiIdx.value] || null;
    });
    const multiReportContent = computed(() => {
      if(!multiSelectedResult.value?.data) return '';
      const d = multiSelectedResult.value.data;
      const tab = reportTabs[activeReportTab.value];
      let c = '';
      if(tab.key==='analyst_report') {
        const parts = [];
        const sections = [
          {key:'market_report', title:'市场分析师报告'},
          {key:'sentiment_report', title:'社交媒体分析师报告'},
          {key:'news_report', title:'新闻分析师报告'},
          {key:'fundamentals_report', title:'基本面分析师报告'},
        ];
        for(const s of sections) {
          const val = d.final_state?.[s.key];
          if(val && typeof val === 'string' && val.trim()) parts.push(`## ${s.title}\n\n${val}`);
        }
        c = parts.length > 0 ? parts.join('\n\n---\n\n') : '暂无分析师报告数据';
      } else if(tab.key==='debate') {
        c='';
        const debateState = d.final_state?.investment_debate_state;
        if(debateState) {
          if(debateState.bull_history) c += `### 看多方观点\n${debateState.bull_history}\n\n`;
          if(debateState.bear_history) c += `### 看空方观点\n${debateState.bear_history}\n\n`;
        }
        if(!c.trim()) c='暂无辩论记录';
      } else if(tab.key==='decision') {
        c=`## 交易信号: ${d.signal||'N/A'}\n\n`;
        if(d.final_state?.final_trade_decision) c+=`${d.final_state.final_trade_decision}\n\n`;
        else c+='暂无最终交易决策，请重新运行分析';
      } else if(tab.key==='risk') {
        c='';
        const riskState = d.final_state?.risk_debate_state;
        if(riskState) {
          if(riskState.risky_history) c+=`### 激进观点\n${riskState.risky_history}\n\n`;
          if(riskState.safe_history) c+=`### 保守观点\n${riskState.safe_history}\n\n`;
          if(riskState.neutral_history) c+=`### 中性观点\n${riskState.neutral_history}\n\n`;
        }
        if(!c.trim()) c='暂无风控报告';
      }
      try{return marked.parse(c||'No data');}catch{return c||'No data';}
    });

    // --- History ---
    const historyTasks=ref([]); const historyFilter=reactive({type:'',status:''});
    const historyTasksLoading = ref(false);
    const historyTasksHasMore = ref(false);
    const historyTasksOffset = ref(0);
    const historyTasksTotal = ref(0);
    async function loadHistory() {
      historyTasks.value = [];
      historyTasksOffset.value = 0;
      historyTasksTotal.value = 0;
      historyTasksHasMore.value = false;
      await loadMoreHistoryTasks(true);
    }
    async function loadMoreHistoryTasks(reset = false) {
      if(historyTasksLoading.value) return;
      historyTasksLoading.value = true;
      try {
        const baseParams = [];
        if(historyFilter.type) baseParams.push(`task_type=${encodeURIComponent(historyFilter.type)}`);
        if(historyFilter.status) baseParams.push(`status=${encodeURIComponent(historyFilter.status)}`);
        if(reset) {
          try {
            const countPath = `/tasks/count${baseParams.length ? `?${baseParams.join('&')}` : ''}`;
            const countRes = await api('GET', countPath);
            historyTasksTotal.value = countRes?.total || 0;
          } catch {
            historyTasksTotal.value = 0;
          }
        }
        const offset = reset ? 0 : historyTasksOffset.value;
        const params = baseParams.concat([`limit=${HISTORY_TASK_PAGE_SIZE}`, `offset=${offset}`]);
        const rows = await api('GET', `/tasks?${params.join('&')}`);
        historyTasks.value = reset ? rows : historyTasks.value.concat(rows);
        historyTasksOffset.value = offset + rows.length;
        if(historyTasksTotal.value > 0) {
          historyTasksHasMore.value = historyTasks.value.length < historyTasksTotal.value;
        } else {
          historyTasksTotal.value = historyTasks.value.length;
          historyTasksHasMore.value = rows.length === HISTORY_TASK_PAGE_SIZE;
        }
      } catch {
        if(reset) {
          historyTasks.value = [];
          historyTasksTotal.value = 0;
        }
        historyTasksHasMore.value = false;
      } finally {
        historyTasksLoading.value = false;
      }
    }
    function viewTask(id){
      const t = historyTasks.value.find(x=>x.task_id===id) || recentTasks.value.find(x=>x.task_id===id);
      if(t && (t.status==='running'||t.status==='pending')){
        openMonitor(id);
      } else {
        loadTaskResult(id);
      }
    }
    async function rerunTask(t) {
      try{
        const c=JSON.parse(t.config||'{}'),tk=JSON.parse(t.tickers||'[]');
        if(t.task_type==='single_stock'&&tk.length===1){
          singleForm.selected_file='';
          singleFileInfo.value=null;
          singleForm.trade_date=t.trade_date;
          singleForm.llm_provider=c.llm_provider||'zhipu';
          singleForm.depth=c.max_debate_rounds||1;
          singleForm.start_date=c.start_date||'';
          singleForm.end_date=c.end_date||t.trade_date;
          navigate('single-stock');
        } else if(t.task_type==='gat_portfolio'){
          gatForm.start_date=c.start_date||''; gatForm.trade_date=t.trade_date; gatForm.llm_provider=c.llm_provider||'zhipu'; gatForm.depth=c.analysis_depth||c.max_debate_rounds||1; gatForm.rounds=c.max_debate_rounds||3; gatSelectedStocks.value=[...tk]; navigate('multi-stock'); multiAnalysisMode.value='gat_predict'; loadGATModelStatus();
        } else if(t.task_type==='deeparies_portfolio'){
          deepariesForm.start_date = c.start_date || '';
          deepariesForm.trade_date = t.trade_date;
          deepariesForm.model = c.deeparies_model || 'iTransformer';
          deepariesForm.train_epochs = Number(c.deeparies_train_epochs || 1);
          deepariesForm.use_gpu = c.deeparies_use_gpu !== false;
          deepariesSelectedStocks.value = [...tk];
          navigate('multi-stock');
          multiAnalysisMode.value = 'deeparies_portfolio';
        } else { multiForm.tickers_text=tk.join(', '); multiForm.end_date=t.trade_date; navigate('multi-stock'); }
      }catch(e){alert(e.message);}
    }

    // --- K-line ---
    const klinePresets = ref({});
    const klineForm = reactive({
      preset: '',
      ts_code: '',
      start_date: '',
      end_date: todayStr,
      show_ma5: true,
      show_ma10: true,
      show_ma20: true,
      show_ma60: false,
      show_macd: true,
    });
    const klineData = ref([]);
    const klineLoading = ref(false);
    const klineError = ref('');

    async function loadKlinePresets() {
      try {
        const d = await api('GET', '/kline/presets');
        klinePresets.value = d;
      } catch {}
      // default dates: 180 days back
      if (!klineForm.start_date) {
        const end = new Date(klineForm.end_date || todayStr);
        const start = new Date(end);
        start.setMonth(start.getMonth() - 6);
        klineForm.start_date = start.toISOString().slice(0, 10);
      }
    }

    function onKlinePresetChange() {
      const name = klineForm.preset;
      if (name && klinePresets.value[name]) {
        klineForm.ts_code = klinePresets.value[name];
      }
    }

    async function fetchKlineData() {
      if (!klineForm.ts_code.trim()) { klineError.value = '请输入股票代码'; return; }
      klineLoading.value = true;
      klineError.value = '';
      try {
        const params = new URLSearchParams({ ts_code: klineForm.ts_code.trim() });
        if (klineForm.start_date) params.set('start_date', klineForm.start_date.replace(/-/g, ''));
        if (klineForm.end_date) params.set('end_date', klineForm.end_date.replace(/-/g, ''));
        const res = await fetch(`${API_BASE}/kline/daily?${params}`);
        if (!res.ok) { const e = await res.json().catch(() => ({ detail: res.statusText })); throw new Error(e.detail || res.statusText); }
        const json = await res.json();
        klineData.value = json.data || [];
        await nextTick();
        renderKlineChart();
      } catch (e) {
        klineError.value = e.message;
        klineData.value = [];
      } finally {
        klineLoading.value = false;
      }
    }

    function renderKlineChart() {
      const data = klineData.value;
      if (!data.length || typeof Plotly === 'undefined') return;

      // Convert "20260520" -> "2026-05-20" for Plotly
      const fmtDate = s => s && s.length === 8 ? s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6,8) : s;
      const dates = data.map(r => fmtDate(r.trade_date));
      const opens = data.map(r => r.open);
      const highs = data.map(r => r.high);
      const lows = data.map(r => r.low);
      const closes = data.map(r => r.close);
      const vols = data.map(r => (r.vol || 0) / 10000);
      const showMacd = klineForm.show_macd;

      // Row height fractions: K-line 60%, Volume 15%, MACD 25%
      const kTop = 1, kBot = showMacd ? 0.40 : 0.28;
      const vTop = kBot - 0.02, vBot = showMacd ? 0.22 : 0;
      const mTop = 0.18, mBot = 0;

      const traces = [];

      // 1) Candlestick - xaxis1/yaxis1
      traces.push({
        type: 'candlestick', x: dates, open: opens, high: highs, low: lows, close: closes,
        increasing: { line: { color: '#ef4444' } }, decreasing: { line: { color: '#22c55e' } },
        name: 'K线', xaxis: 'x', yaxis: 'y',
      });

      // MA lines - same xaxis/yaxis as candlestick
      const maConfig = [
        { key: 'ma5', label: 'MA5', color: '#facc15', show: klineForm.show_ma5 },
        { key: 'ma10', label: 'MA10', color: '#3b82f6', show: klineForm.show_ma10 },
        { key: 'ma20', label: 'MA20', color: '#f97316', show: klineForm.show_ma20 },
        { key: 'ma60', label: 'MA60', color: '#a855f7', show: klineForm.show_ma60 },
      ];
      for (const m of maConfig) {
        if (!m.show) continue;
        const y = data.map(r => r[m.key]);
        // connectgaps handles null values
        traces.push({
          type: 'scatter', mode: 'lines', x: dates, y,
          line: { color: m.color, width: 1.2 }, name: m.label,
          xaxis: 'x', yaxis: 'y', connectgaps: true,
        });
      }

      // 2) Volume - xaxis2/yaxis2
      const volColors = closes.map((c, i) => c >= opens[i] ? '#ef4444' : '#22c55e');
      traces.push({
        type: 'bar', x: dates, y: vols,
        marker: { color: volColors, opacity: 0.7 },
        name: '成交量(万)', xaxis: 'x2', yaxis: 'y2',
      });

      // 3) MACD - xaxis3/yaxis3
      if (showMacd) {
        const dif = data.map(r => r.dif);
        const dea = data.map(r => r.dea);
        const hist = data.map(r => r.macd_hist);
        const histColors = hist.map(v => (v == null || v >= 0 ? '#ef4444' : '#22c55e'));
        traces.push({ type: 'bar', x: dates, y: hist, marker: { color: histColors, opacity: 0.8 }, name: 'MACD柱', xaxis: 'x3', yaxis: 'y3' });
        traces.push({ type: 'scatter', mode: 'lines', x: dates, y: dif, line: { color: '#3b82f6', width: 1.5 }, name: 'DIF', xaxis: 'x3', yaxis: 'y3', connectgaps: true });
        traces.push({ type: 'scatter', mode: 'lines', x: dates, y: dea, line: { color: '#f97316', width: 1.5 }, name: 'DEA', xaxis: 'x3', yaxis: 'y3', connectgaps: true });
      }

      const layout = {
        title: { text: `${klineForm.ts_code} 日K线`, font: { size: 18, color: '#333' } },
        plot_bgcolor: '#fff', paper_bgcolor: '#fff',
        font: { color: '#333' }, height: 800, hovermode: 'x unified',
        showlegend: true,
        legend: { orientation: 'h', y: 1.02, x: 1, xanchor: 'right' },
        margin: { l: 60, r: 20, t: 50, b: 30 },
        // Row 1: K-line
        xaxis: { showgrid: true, gridcolor: '#eee', domain: [0, 1], anchor: 'y', showticklabels: false },
        yaxis: { title: '价格', domain: [kBot, kTop], anchor: 'x', showgrid: true, gridcolor: '#eee' },
        // Row 2: Volume
        xaxis2: { showgrid: false, domain: [0, 1], anchor: 'y2', showticklabels: false },
        yaxis2: { title: '万手', domain: [vBot, vTop], anchor: 'x2', showgrid: false },
        // Row 3: MACD
        xaxis3: { showgrid: false, domain: [0, 1], anchor: 'y3', showticklabels: true },
      };
      if (showMacd) {
        layout.yaxis3 = { title: 'MACD', domain: [mBot, mTop], anchor: 'x3', showgrid: false };
        // zero line
        layout.shapes = [{ type: 'line', x0: 0, x1: 1, y0: 0, y1: 0, xref: 'x3 domain', yref: 'y3', line: { color: '#aaa', width: 1, dash: 'dot' } }];
      } else {
        // without MACD, show x ticks on volume row
        layout.xaxis2 = { showgrid: false, domain: [0, 1], anchor: 'y2', showticklabels: true };
      }

      Plotly.newPlot('kline-chart', traces, layout, { responsive: true });
    }

    // Re-render chart when MA/MACD toggles change
    watch([
      () => klineForm.show_ma5, () => klineForm.show_ma10,
      () => klineForm.show_ma20, () => klineForm.show_ma60,
      () => klineForm.show_macd,
    ], () => {
      if (klineData.value.length) renderKlineChart();
    });

    // --- Settings ---
    const settings=reactive({zhipu_api_key:'',openai_api_key:'',deepseek_api_key:''}); const settingsLoaded=ref(false); const configTemplates=ref([]);
    async function loadSettings() { try{const d=await api('GET','/config/api-keys');settings.zhipu_api_key=d.zhipu_api_key||'';settings.openai_api_key=d.openai_api_key||'';settings.deepseek_api_key=d.deepseek_api_key||'';settingsLoaded.value=true;}catch{settingsLoaded.value=true;} }
    async function saveSettings() { try{await api('PUT','/config/api-keys',settings);alert('设置已保存');}catch(e){alert(e.message);} }

    onMounted(()=>{
      loadDashboard();loadLocalData();
      // 页面加载时根据当前 provider 同步模型名称，避免默认值与 provider 不匹配
      const sp=PROVIDER_PRESETS[singleForm.llm_provider];
      if(sp){singleForm.deep_think_llm=sp.default_deep;singleForm.quick_think_llm=sp.default_quick;}
      const mp=PROVIDER_PRESETS[multiForm.llm_provider];
      if(mp){multiForm.deep_think_llm=mp.default_deep;multiForm.quick_think_llm=mp.default_quick;}
      const cp=PROVIDER_PRESETS[compForm.llm_provider];
      if(cp){compForm.deep_think_llm=cp.default_deep;compForm.quick_think_llm=cp.default_quick;}
      const gp=PROVIDER_PRESETS[gatForm.llm_provider];
      if(gp){gatForm.deep_think_llm=gp.default_deep;}
      const bp=PROVIDER_PRESETS[backtestProvider.value];
      if(bp) backtestModel.value=bp.default_deep;
      loadGATModelStatus();
    });
    onUnmounted(()=>{if(ws){ws.close();ws=null;}if(backtestPollTimer){clearTimeout(backtestPollTimer);backtestPollTimer=null;}});

    return {
      currentPage,sidebarCollapsed,navItems,navigate,
      stats,recentTasks,localDataList,filteredLocalDataList,marketFilter,marketLabel,extractTickerFromFile,
      analystOptions,depthOptions,singleForm,singleFileInfo,singleFileInput,
      singleDeepModels,singleQuickModels,singleProviderBuiltIn,
      onProviderChange,onFileChange,onFileUpload,submitSingleStock,
      multiForm,multiDeepModels,multiQuickModels,multiProviderBuiltIn,onMultiProviderChange,submitMultiStock,
      addMultiStock,removeMultiStock,onMultiStockFileChange,
      multiAnalysisMode,
      compForm,compDeepModels,compQuickModels,compProviderBuiltIn,onCompProviderChange,submitComparative,submitPortfolio,portfolioSelectedStocks,togglePortfolioStock,
      deepariesForm,deepariesSelectedStocks,deepariesAvailableStocks,toggleDeepAriesStock,submitDeepAriesPortfolio,
      gatForm,gatModelStatus,gatSelectedStocks,gatAvailableStocks,gatDeepModels,gatProviderBuiltIn,onGATProviderChange,toggleGATStock,loadGATModelStatus,submitGATPortfolio,
      monitorTaskId,monitorTask,monitorLogs,logContainer,progressPercent,progressText,
      cancelMonitorTask,refreshMonitor,
      resultTaskId,resultData,activeReportTab,reportTabs,activeReportContent,exportResult,
      selectedMultiTicker,multiResultItems,multiSelectedResult,multiReportContent,multiSummaryData,hasResultSection,portfolioData,portfolioOptData,portfolioWeightScan,portfolioStrategyReports,portfolioStrategyRows,portfolioSelectedStrategy,portfolioSelectedStrategyRow,portfolioRoundIdx,portfolioSelectedRound,selectedMultiIdx,portfolioMethodMeta,portfolioStrategyLabel,
      backtestData,backtestLoading,runBacktest,backtestTasks,backtestSelectedTask,backtestTickerResults,selectBacktestTask,loadBacktestTasks,loadMoreBacktestTasks,backtestTasksLoading,backtestTasksHasMore,backtestTasksTotal,
      backtestProvider,backtestModel,backtestApiKey,backtestModels,backtestProviderBuiltIn,onBacktestProviderChange,backtestReportHtml,
      backtestHistory,loadBacktestHistory,viewBacktestHistory,exportBacktestPdf,allBacktestHistory,loadMoreAllBacktestHistory,backtestHistoryLoading,allBacktestHistoryHasMore,allBacktestHistoryTotal,
      backtestSelectedTaskMeta,isPortfolioBacktestTask,portfolioBacktestCandidates,backtestCompareTask,portfolioBacktestData,portfolioBacktestLoading,portfolioBacktestRows,runPortfolioWeightBacktest,
      historyTasks,historyFilter,loadHistory,loadMoreHistoryTasks,historyTasksLoading,historyTasksHasMore,historyTasksTotal,viewTask,rerunTask,
      settings,settingsLoaded,configTemplates,loadSettings,saveSettings,
      klinePresets,klineForm,klineData,klineLoading,klineError,loadKlinePresets,onKlinePresetChange,fetchKlineData,
      statusLabel,modeLabel,formatTime,tryMarkdown,tryTradingPlanMarkdown,PROVIDER_PRESETS,todayStr,
    };
  },
});

app.mount('#app');
