/* Operator chat and Hugging Face import controls. */
(() => {
  const byId = (name) => document.getElementById(name);
  const field = (name) => byId('pilot-' + name);
  const model = field('model');
  const messages = field('messages');
  const input = field('text');
  const feedback = field('feedback');
  const importFeedback = field('import-feedback');
  const importForm = field('import-form');
  const search = field('search');
  const conversations = field('conversations');
  let profiles = [];
  let current = null;
  let status = null;
  let stream = null;
  let starting = false;
  let pinnedUrl = null;
  let loadSequence = 0;
  const validationLabels = {engine_benchmark: 'Benchmark no motor', gateway_verified: 'Validado pelo gateway'};

  async function send(path, method = 'GET', data, signal) {
    const response = await fetch(path, {
      method, headers: authHeaders(), signal,
      body: data === undefined ? undefined : JSON.stringify(data)
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      const detail = error.detail ?? error.error?.message;
      const message = Array.isArray(detail) ? detail.map((entry) => entry.msg).join(' · ') : detail;
      throw new Error(message || 'Falha na solicitação (' + response.status + ').');
    }
    return response;
  }

  async function api(path, method, data) {
    return (await send(path, method, data)).json();
  }

  function threadPath(id) {
    return '/api/chat/conversations' + (id ? '/' + encodeURIComponent(id) : '');
  }

  function option(value, label) {
    const entry = document.createElement('option');
    entry.value = value;
    entry.textContent = label;
    return entry;
  }

  function describeProfile() {
    const profile = profiles.find((item) => item.slug === model.value);
    if (!profile) {
      field('profile').textContent = '';
      return;
    }
    const label = validationLabels[profile.validation] ?? 'Experimental';
    field('profile').textContent = [
      profile.preferred_gpu, profile.context_length.toLocaleString('pt-BR') + ' tokens',
      'Cache ' + profile.kv_cache_type, label,
      profile.file_size_bytes ? (profile.file_size_bytes / 1e9).toFixed(2) + ' GB' : ''
    ].filter(Boolean).join(' · ');
  }

  async function loadProfiles(selected) {
    profiles = await api('/api/profiles');
    const available = profiles.filter((item) => item.enabled);
    const existingSelection = selected || model.value;
    model.replaceChildren(...available.map((item) => option(item.slug, item.display_name)));
    if (available.some((item) => item.slug === existingSelection)) model.value = existingSelection;
    const wake = byId('wakeProfileSelect');
    const wakeValue = wake.value;
    wake.replaceChildren(...available.map((item) => option(item.slug, item.display_name + ' (' + item.preferred_gpu + ')')));
    if (available.some((item) => item.slug === wakeValue)) wake.value = wakeValue;
    describeProfile();
    updateCatalog();
  }

  function updateCatalog() {
    const rows = field('catalog-rows');
    rows.replaceChildren(...profiles.map((profile) => {
      const row = document.createElement('tr');
      const values = [
        profile.slug, profile.hf_repo + ' (' + profile.hf_filename + ')',
        profile.preferred_gpu + (profile.fallback_gpu ? ' → ' + profile.fallback_gpu : ''),
        profile.context_length, profile.kv_cache_type,
        validationLabels[profile.validation] ?? 'Experimental'
      ];
      for (const value of values) {
        const cell = document.createElement('td');
        cell.className = 'py-2.5 pr-3';
        cell.textContent = value;
        row.append(cell);
      }
      const action = document.createElement('td');
      const remove = document.createElement('button');
      remove.textContent = 'Remover';
      remove.className = 'text-rose-400 hover:underline';
      remove.addEventListener('click', () => { void deleteProfile(profile.slug); });
      action.append(remove);
      row.append(action);
      return row;
    }));
  }

  function applyStatus(next) {
    status = next;
    byId('statusBadge').textContent = status.status;
    byId('activeGpu').textContent = status.active_gpu || '—';
    byId('activeModel').textContent = status.active_profile_slug || '—';
    byId('cuBalance').textContent = status.usage.balance_cu === null ? '—' : status.usage.balance_cu.toFixed(1) + ' CU';
    byId('idleInfo').textContent = status.idle_seconds + 's / ' + status.idle_ttl_seconds + 's';
    updateControls();
  }

  async function refreshStatus() {
    if (!keyInput.value) return;
    const key = keyInput.value;
    try {
      const next = await api('/api/status');
      if (key !== keyInput.value) return;
      applyStatus(next);
    } catch (error) {
      if (key !== keyInput.value) return;
      status = null;
      updateControls();
      field('runtime').textContent = error.message;
    }
  }
  window.refreshPilotStatus = refreshStatus;

  function updateControls() {
    const profile = profiles.find((item) => item.slug === current?.profile_slug);
    const ready = status?.status === 'READY' && status.tunnel_alive && status.active_profile_slug === current?.profile_slug;
    const preparing = ['PROVISIONING', 'BOOTSTRAPPING', 'DRAINING'].includes(status?.status);
    const locked = status?.session_lock?.active && status.session_lock.session_id !== current?.id;
    model.disabled = !profiles.some((item) => item.enabled) || !!stream;
    field('new').disabled = model.disabled;
    field('start').disabled = !profile?.enabled || !status || ready || preparing || starting || locked || !!stream;
    field('unlock').hidden = !current || !locked || !!stream;
    field('unlock').disabled = !!status?.in_flight_requests;
    field('send').disabled = !ready || locked || !!stream || !profile?.enabled;
    input.disabled = !current || !!stream || !profile?.enabled;
    field('stop').hidden = !stream;
    field('delete').hidden = !current || !!stream;
    field('search-label').hidden = !current || !profile?.search_supported;
    search.checked = !!current?.search_enabled;
    search.disabled = !!stream;
    const labels = {
      SLEEPING: 'Runtime desligado', PROVISIONING: 'Provisionando no Colab',
      BOOTSTRAPPING: 'Preparando o modelo', READY: 'Runtime pronto',
      DRAINING: 'Encerrando runtime', ERROR: 'Falha no runtime'
    };
    let runtime = status ? labels[status.status] ?? status.status : 'Informe a chave de administração para carregar o chat.';
    if (status?.active_gpu) runtime += ' · ' + status.active_gpu;
    if (status?.status === 'READY' && !status.tunnel_alive) runtime += ' · aguardando túnel';
    if (status?.last_error) runtime += ' · ' + status.last_error;
    if (locked && current) runtime += ' · reservado por outra sessão';
    if (profile && ready && profile.search_supported && !profile.search_provider_ready) runtime += ' · provedor de busca sem chave';
    field('runtime').textContent = runtime;
    field('thread-title').textContent = current
      ? (profile?.display_name ?? current.profile_slug) + ' · ' + current.title
      : 'Selecione ou crie uma conversa';
  }

  async function listThreads() {
    const threads = await api(threadPath());
    conversations.replaceChildren(...threads.map((thread) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = thread.title;
      button.setAttribute('aria-current', String(current?.id === thread.id));
      button.addEventListener('click', () => {
        if (!stream) void openThread(thread.id).catch((error) => { feedback.textContent = error.message; });
      });
      return button;
    }));
    return threads;
  }

  function message(role, text) {
    const article = document.createElement('article');
    article.className = 'pilot-turn';
    const title = document.createElement('strong');
    title.textContent = role;
    const body = document.createElement('p');
    body.textContent = text;
    article.append(title, body);
    messages.append(article);
    messages.scrollTop = messages.scrollHeight;
    return {article, body};
  }

  function addSources(article, sources) {
    if (!sources?.length) return;
    const list = document.createElement('ul');
    list.setAttribute('aria-label', 'Fontes');
    for (const source of sources) {
      let url;
      try { url = new URL(source.url); } catch { continue; }
      if (!['https:', 'http:'].includes(url.protocol)) continue;
      const item = document.createElement('li');
      if (Number.isInteger(source.id)) item.value = source.id;
      const link = document.createElement('a');
      link.textContent = source.title;
      link.href = url.href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      item.append(link);
      list.append(item);
    }
    article.append(list);
  }

  function drawHistory(turns) {
    messages.replaceChildren();
    for (const turn of turns) {
      const user = message('Você', turn.user_text);
      if (turn.status === 'complete') {
        addSources(message('Modelo', turn.assistant_text).article, turn.sources);
      } else if (turn.status === 'failed') {
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.textContent = 'Tentar novamente';
        retry.addEventListener('click', () => {
          if (!field('send').disabled) void runTurn(turn.user_text, turn.request_id);
        });
        user.article.append(retry);
      } else {
        user.article.append(document.createTextNode(' Geração em andamento.'));
      }
    }
  }

  async function openThread(id) {
    const seq = ++loadSequence;
    const result = await api(threadPath(id));
    if (seq !== loadSequence) return;
    current = result;
    sessionStorage.setItem('colab_pilot_thread', id);
    drawHistory(current.turns);
    updateControls();
    await listThreads();
  }

  function requestId() {
    if (crypto.randomUUID) return crypto.randomUUID();
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    const hex = [...bytes].map((value) => value.toString(16).padStart(2, '0')).join('');
    return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
  }

  async function streamEvents(response, emit) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let remaining = '';
    try {
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        remaining += decoder.decode(value, {stream: true});
        const parts = remaining.split(/\r?\n\r?\n/);
        remaining = parts.pop();
        for (const part of parts) {
          const lines = part.split(/\r?\n/);
          const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim();
          const data = lines.filter((line) => line.startsWith('data:')).map((line) => line.slice(5)).join('\n');
          if (event && data) emit(event, JSON.parse(data));
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  async function runTurn(text, id = requestId()) {
    const thread = current?.id;
    if (!thread || !text.trim() || stream) return;
    const controller = new AbortController();
    stream = controller;
    updateControls();
    feedback.textContent = 'Aguardando resposta…';
    let finished = false;
    let provisional;
    let failure = '';
    try {
      const response = await send(threadPath(thread) + '/turns', 'POST', {text, request_id: id}, controller.signal);
      input.value = '';
      if (response.headers.get('content-type')?.includes('text/event-stream')) {
        drawHistory(current.turns.filter((turn) => turn.request_id !== id));
        message('Você', text);
        await streamEvents(response, (event, data) => {
          if (event === 'delta') {
            provisional ??= message('Modelo', '');
            provisional.body.append(document.createTextNode(data.text));
            messages.scrollTop = messages.scrollHeight;
            feedback.textContent = 'Respondendo…';
          } else if (event === 'search') {
            feedback.textContent = 'Buscando na web…';
          } else if (event === 'done') {
            if (provisional) addSources(provisional.article, data.sources);
            finished = true;
            if (data.search_without_citations) feedback.textContent = 'A resposta do modelo não citou os resultados da busca.';
            else feedback.textContent = data.finish_reason === 'length' ? 'Resposta encerrada no limite de saída.' : '';
          } else if (event === 'error') {
            failure = data.message;
          }
        });
      } else {
        finished = true;
        feedback.textContent = '';
      }
      if (!finished) throw new Error(failure || 'A geração foi interrompida.');
    } catch (error) {
      feedback.textContent = controller.signal.aborted ? 'Geração interrompida.' : error.message;
    } finally {
      stream = null;
      if (current?.id === thread) {
        await openThread(thread).catch((error) => { feedback.textContent = error.message; });
        await refreshStatus();
      }
      updateControls();
    }
  }

  async function startThreadRuntime() {
    if (!current || starting) return;
    starting = true;
    updateControls();
    feedback.textContent = 'Iniciando o runtime…';
    try {
      const result = await api('/api/runtime/up', 'POST', {profile_slug: current.profile_slug});
      applyStatus(result.status);
      feedback.textContent = 'Modelo pronto.';
    } catch (error) {
      feedback.textContent = error.message;
    } finally {
      starting = false;
      await refreshStatus();
    }
  }

  async function connect() {
    const seq = ++loadSequence;
    current = null;
    status = null;
    profiles = [];
    model.replaceChildren();
    conversations.replaceChildren();
    messages.replaceChildren();
    describeProfile();
    updateControls();
    if (!keyInput.value) return;
    try {
      await loadProfiles();
      if (seq !== loadSequence) return;
      await refreshStatus();
      const threads = await listThreads();
      if (seq !== loadSequence) return;
      const saved = sessionStorage.getItem('colab_pilot_thread');
      const thread = threads.find((row) => row.id === saved) ?? threads[0];
      feedback.textContent = '';
      if (thread) await openThread(thread.id);
    } catch (error) {
      feedback.textContent = error.message;
    }
  }

  model.addEventListener('change', describeProfile);
  field('new').addEventListener('click', async () => {
    try {
      const thread = await api(threadPath(), 'POST', {profile_slug: model.value});
      input.value = '';
      await openThread(thread.id);
      input.focus();
    } catch (error) {
      feedback.textContent = error.message;
    }
  });
  field('start').addEventListener('click', startThreadRuntime);
  field('stop').addEventListener('click', () => stream?.abort());
  field('unlock').addEventListener('click', async () => {
    try {
      const result = await api('/api/runtime/unlock', 'POST');
      applyStatus(result.status);
    } catch (error) {
      feedback.textContent = error.message;
    }
  });
  field('compose').addEventListener('submit', (event) => {
    event.preventDefault();
    if (!field('send').disabled) void runTurn(input.value);
  });
  search.addEventListener('change', async () => {
    try {
      const id = current.id;
      const data = await api(threadPath(id), 'PATCH', {search_enabled: search.checked});
      if (current?.id === id) current.search_enabled = data.search_enabled;
    } catch (error) {
      feedback.textContent = error.message;
    }
    updateControls();
  });
  field('delete').addEventListener('click', async () => {
    if (!current || !window.confirm('Apagar esta conversa e seu histórico?')) return;
    try {
      await api(threadPath(current.id), 'DELETE');
      sessionStorage.removeItem('colab_pilot_thread');
      input.value = '';
      await connect();
    } catch (error) {
      feedback.textContent = error.message;
    }
  });
  keyInput.addEventListener('change', connect);
  keyInput.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    keyInput.dispatchEvent(new Event('change'));
  });

  field('url').addEventListener('input', () => {
    pinnedUrl = null;
    importForm.hidden = true;
    importFeedback.textContent = '';
  });
  field('preview-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const url = field('url').value;
    importFeedback.textContent = 'Consultando metadados…';
    importForm.hidden = true;
    try {
      const file = await api('/api/catalog/preview', 'POST', {url});
      if (url !== field('url').value) return;
      pinnedUrl = file.pinned_url;
      const name = file.hf_filename.split('/').pop().replace(/\.gguf$/i, '');
      field('name').value = name;
      field('slug').value = name.toLowerCase().slice(0, 73) + '-hf';
      importFeedback.textContent = [file.hf_filename, (file.file_size_bytes / 1e9).toFixed(2) + ' GB',
        file.quantization, 'Revisão ' + file.hf_revision, 'Experimental'].filter(Boolean).join(' · ');
      importForm.hidden = false;
    } catch (error) {
      if (url === field('url').value) importFeedback.textContent = error.message;
    }
  });
  importForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!pinnedUrl) return;
    const button = importForm.querySelector('button[type=submit]');
    button.disabled = true;
    try {
      const profile = await api('/api/catalog/import', 'POST', {
        url: pinnedUrl, slug: field('slug').value, display_name: field('name').value,
        preferred_gpu: field('gpu').value, context_length: field('context').valueAsNumber,
        kv_cache_type: field('cache').value
      });
      importFeedback.textContent = 'Perfil experimental adicionado e disponível no seletor de modelos.';
      importForm.hidden = true;
      await loadProfiles(profile.slug);
      updateControls();
    } catch (error) {
      importFeedback.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });

  void connect();
  window.setInterval(refreshStatus, 2500);
})();
