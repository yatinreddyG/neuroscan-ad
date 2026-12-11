// Slice-by-slice viewer: choosing a slice shows its own MRI slice and heat map in the main viewer.
(function () {
  const thumbs = [...document.querySelectorAll('.slice-thumb')];
  const sliceImg = document.getElementById('sliceImg'), camImg = document.getElementById('camImg'), cap = document.getElementById('viewCaption');
  if (!thumbs.length || !sliceImg || !camImg) return;
  thumbs.forEach(b => b.addEventListener('click', () => {
    sliceImg.src = b.dataset.slice; camImg.src = b.dataset.cam;
    if (cap) cap.textContent = 'Showing ' + b.dataset.caption;
    thumbs.forEach(t => { t.classList.toggle('active', t === b); t.setAttribute('aria-pressed', String(t === b)); });
  }));
})();
