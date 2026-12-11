// Theme toggle (remembered per browser) and shared chart colours.
(function () {
  const root = document.documentElement;
  document.querySelectorAll('[data-theme-toggle]').forEach(btn => btn.addEventListener('click', () => {
    const t = root.dataset.bsTheme === 'dark' ? 'light' : 'dark';
    root.dataset.bsTheme = t;
    try { localStorage.setItem('theme', t); } catch (e) {}
    window.dispatchEvent(new Event('themechange'));
  }));
})();
window.cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
window.stageColours = () => ['--s0', '--s1', '--s2', '--s3'].map(cssVar);
