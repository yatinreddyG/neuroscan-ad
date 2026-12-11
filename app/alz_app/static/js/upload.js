// Upload tray: drag and drop, thumbnails, slice count, busy button. Used by New scan and Try a scan.
(function () {
  const input = document.getElementById('slices'), tray = document.getElementById('tray'), strip = document.getElementById('strip'), count = document.getElementById('count');
  function show(files) {
    strip.innerHTML = '';
    const list = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    list.slice(0, 16).forEach(f => {
      const fig = document.createElement('figure'), img = document.createElement('img'), cap = document.createElement('figcaption');
      img.src = URL.createObjectURL(f); img.alt = ''; cap.textContent = f.name.length > 18 ? '…' + f.name.slice(-17) : f.name; cap.title = f.name; fig.append(img, cap); strip.appendChild(fig);
    });
    if (list.length > 16) strip.insertAdjacentHTML('beforeend', `<span class="hint align-self-center">and ${list.length - 16} more</span>`);
    count.textContent = list.length ? `${list.length} slice${list.length > 1 ? 's' : ''} chosen` + (list.length >= 3 ? ', multi-slice mode' : '') : 'No files chosen';
  }
  input.addEventListener('change', () => show(input.files));
  ['dragenter', 'dragover'].forEach(e => tray.addEventListener(e, ev => { ev.preventDefault(); tray.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(e => tray.addEventListener(e, ev => { ev.preventDefault(); tray.classList.remove('drag'); }));
  tray.addEventListener('drop', ev => { input.files = ev.dataTransfer.files; show(input.files); });
  document.getElementById('scanForm').addEventListener('submit', () => {
    const b = document.getElementById('submitBtn'); b.disabled = true; b.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Analysing';
  });
})();
