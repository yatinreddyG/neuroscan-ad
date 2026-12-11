// Hospital finder: calls /api/hospitals and shows results on a Leaflet map.
(function () {
  document.querySelectorAll('.hospital-finder').forEach(root => {
    const $ = s => root.querySelector(s);
    const map = L.map($('.hf-map')).setView([17.385, 78.4867], 11);          // Hyderabad by default
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
    const layer = L.layerGroup().addTo(map);
    let data = null, current = 'specialist';
    const icon = c => L.divIcon({ className: '', html: `<div style="background:${c};width:14px;height:14px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 2px #000"></div>` });
    const esc = s => (s || '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
    const status = (t, err) => { $('.hf-status').textContent = t; $('.hf-status').style.color = err ? 'var(--danger)' : ''; };

    function render() {
      layer.clearLayers();
      if (!data) return;
      const c = data.centre;
      L.marker([c.lat, c.lon]).addTo(layer).bindPopup('Search centre: ' + esc(c.label));
      const bounds = [[c.lat, c.lon]];
      const markers = {};
      ['specialist', 'general'].forEach(kind => data[kind].forEach((p, i) => {
        const m = L.marker([p.lat, p.lon], { icon: icon(kind === 'specialist' ? '#1D5C47' : '#1565C0'), opacity: kind === current ? 1 : 0.45 }).addTo(layer)
          .bindPopup(`<b>${esc(p.name)}</b><br>${esc(p.address)}<br>${p.distance_km} km away. <a href="${p.directions}" target="_blank" rel="noopener">Directions</a>`);
        markers[kind + i] = m;
        if (kind === current) bounds.push([p.lat, p.lon]);     // zoom to the list being viewed
      }));
      map.fitBounds(bounds, { padding: [30, 30], maxZoom: 14 });
      root.querySelector('.hf-n-specialist').textContent = data.specialist.length;
      root.querySelector('.hf-n-general').textContent = data.general.length;
      const list = $('.hf-list'); list.innerHTML = '';
      const items = data[current];
      if (current === 'specialist' && data.specialist_fallback) {
        list.insertAdjacentHTML('beforeend', `<div class="alert alert-info my-2">No dedicated neurology or memory centre is listed within ${data.specialist_radius_km} km.` +
          (items.length ? ' These large hospitals usually have a neurology department:' : ' Try the Hospitals tab, or ask a nearby hospital for a neurologist referral.') + '</div>');
      } else if (current === 'specialist' && items.length) {
        list.insertAdjacentHTML('beforeend', `<div class="note my-2">Searched up to ${data.specialist_radius_km} km, because these centres are less common.</div>`);
      }
      if (!items.length && !(current === 'specialist' && data.specialist_fallback)) list.insertAdjacentHTML('beforeend', '<div class="empty"><i class="bi bi-search"></i>None found here. Try a larger distance.</div>');
      items.forEach((p, i) => {
        const el = document.createElement('div');
        el.className = 'item';
        el.innerHTML = `<div class="d-flex justify-content-between gap-2"><b>${esc(p.name)}</b><span class="text-nowrap">${p.distance_km} km</span></div>
          <div class="d">${esc(p.address)}</div>${p.note ? `<div class="d"><i class="bi bi-info-circle"></i> ${esc(p.note)}</div>` : ''}<a href="${p.directions}" target="_blank" rel="noopener">Directions in Google Maps</a>`;
        el.addEventListener('click', ev => { if (ev.target.tagName !== 'A') { map.setView([p.lat, p.lon], 15); markers[current + i].openPopup(); } });
        list.appendChild(el);
      });
    }

    async function search(params) {
      status('Searching…');
      params.set('radius', $('.hf-radius').value);
      if (params.has('q')) { const c = map.getCenter(); params.set('blat', c.lat.toFixed(4)); params.set('blon', c.lng.toFixed(4)); }
      try {
        const r = await fetch('/api/hospitals?' + params.toString());
        const j = await r.json();
        if (!j.ok) { status(j.error, true); return; }
        data = j; status(`Showing places within ${j.radius_km} km of ${j.centre.label}.`); render();
      } catch (e) { status('Search failed. Check your connection.', true); }
    }

    // ---- suggestions while typing (debounced; server keeps the API key) ----
    const input = $('.hf-q'), box = $('.hf-suggest');
    let picked = null, items = [], active = -1, timer = null, lastQ = '';
    const closeBox = () => { box.hidden = true; input.setAttribute('aria-expanded', 'false'); active = -1; };
    function showItems(list, msg) {
      items = list; active = -1; box.innerHTML = '';
      if (msg) { box.innerHTML = `<li class="msg">${esc(msg)}</li>`; }
      list.forEach((it, i) => {
        const li = document.createElement('li');
        li.setAttribute('role', 'option'); li.id = 'hfopt' + i;
        li.innerHTML = `<i class="bi bi-geo-alt"></i><div><div>${esc(it.label)}</div><div class="s">${esc(it.sub)}</div></div>`;
        li.addEventListener('mousedown', ev => { ev.preventDefault(); choose(i); });
        box.appendChild(li);
      });
      box.hidden = !(list.length || msg); input.setAttribute('aria-expanded', String(!box.hidden));
    }
    function highlight(i) {
      [...box.querySelectorAll('li[role=option]')].forEach((li, k) => li.classList.toggle('active', k === i));
      active = i; input.setAttribute('aria-activedescendant', i >= 0 ? 'hfopt' + i : '');
    }
    function choose(i) {
      const it = items[i]; if (!it) return;
      picked = it; input.value = it.full; closeBox();
      search(new URLSearchParams({ lat: it.lat, lon: it.lon, label: it.full }));
    }
    input.addEventListener('input', () => {
      picked = null; clearTimeout(timer);
      const q = input.value.trim();
      if (q.length < 3) { closeBox(); return; }
      timer = setTimeout(async () => {
        lastQ = q;
        try {
          const c = map.getCenter();                                    // nearby places first, the rest of the world after
          const j = await (await fetch(`/api/places/suggest?q=${encodeURIComponent(q)}&blat=${c.lat.toFixed(4)}&blon=${c.lng.toFixed(4)}`)).json();
          if (q !== lastQ || input.value.trim() !== q) return;          // a newer keystroke won
          if (!j.ok) { showItems([], j.error); return; }
          showItems(j.items, j.items.length ? '' : 'No matching places. Press Search to try anyway.');
        } catch (e) { closeBox(); }
      }, 300);
    });
    input.addEventListener('keydown', e => {
      if (box.hidden || !items.length) return;
      if (e.key === 'ArrowDown') { e.preventDefault(); highlight((active + 1) % items.length); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); highlight((active - 1 + items.length) % items.length); }
      else if (e.key === 'Enter' && active >= 0) { e.preventDefault(); choose(active); }
      else if (e.key === 'Escape') { closeBox(); }
    });
    input.addEventListener('blur', () => setTimeout(closeBox, 150));

    root.querySelector('.hf-form').addEventListener('submit', e => {
      e.preventDefault();
      const q = input.value.trim();
      if (!q) { status('Enter an area or use your location.', true); return; }
      closeBox();
      if (picked && picked.full === q) search(new URLSearchParams({ lat: picked.lat, lon: picked.lon, label: picked.full }));
      else search(new URLSearchParams({ q }));
    });
    $('.hf-me').addEventListener('click', () => {
      if (!navigator.geolocation) { status('Your browser does not support location.', true); return; }
      status('Getting your location…');
      navigator.geolocation.getCurrentPosition(
        pos => search(new URLSearchParams({ lat: pos.coords.latitude, lon: pos.coords.longitude })),
        () => status('Location permission was denied. Type an area instead.', true), { timeout: 10000 });
    });
    root.querySelectorAll('.hf-tab').forEach(t => t.addEventListener('click', () => {
      root.querySelectorAll('.hf-tab').forEach(x => x.classList.remove('active'));
      t.classList.add('active'); current = t.dataset.list; render();
    }));
    if ($('.hf-q').value.trim()) root.querySelector('.hf-form').requestSubmit();
  });
})();
