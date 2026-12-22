(() => {
  const shell = document.querySelector('.qs-shell');
  const bar = shell.querySelector('.qs-bar');
  const options = bar.querySelectorAll('[aria-controls]');
  const copy = bar.querySelector('.qs-copy');
  let active;
  let timer;

  function select(option) {
    clearTimeout(timer);
    copy.textContent = 'Copy';
    for (const button of options) {
      const pane = document.getElementById(button.getAttribute('aria-controls'));
      button.setAttribute('aria-pressed', String(button === option));
      pane.hidden = button !== option;
      if (!pane.hidden) active = pane.querySelector('code');
    }
  }

  for (const button of options) {
    button.addEventListener('click', () => select(button));
  }
  select(options[0]);
  bar.hidden = false;

  copy.addEventListener('click', async () => {
    const code = active;
    try {
      await navigator.clipboard.writeText(code.textContent);
      if (code !== active) return;
      copy.textContent = 'Copied';
    } catch {
      if (code !== active) return;
      window.getSelection().selectAllChildren(code);
      copy.textContent = 'Selected';
    }
    clearTimeout(timer);
    timer = setTimeout(() => { copy.textContent = 'Copy'; }, 2200);
  });
})();
