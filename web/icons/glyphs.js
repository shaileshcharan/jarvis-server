/* Line icons shared by the tablet screen and Jarvis Studio. */
(function () {
  var L = 'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"';
  var G = function (p) { return '<svg viewBox="0 0 24 24" ' + L + '>' + p + '</svg>'; };
  window.JARVIS_BRANDS = ['youtube', 'youtubemusic', 'chrome', 'whatsapp', 'instagram', 'reelio', 'spotify', 'gmail',
    'netflix', 'primevideo', 'google', 'googlemaps', 'googledrive', 'facebook', 'x', 'telegram', 'discord', 'github',
    'amazon', 'notion', 'figma', 'canva', 'zoom', 'outlook', 'ytmp3', 'camu'];
  /* official logos taken from each website (PNG) */
  window.JARVIS_PNG = ['gmail', 'googledrive', 'outlook', 'ytmp3'];
  window.JARVIS_GLYPHS = {
    desktop: G('<rect x="3" y="4" width="18" height="12.5" rx="2"/><path d="M8.5 20h7M12 16.5V20"/>'),
    voldown: G('<path d="M4 9.5h3.2L12 5.5v13l-4.8-4H4z"/><path d="M16 12h5"/>'),
    volup: G('<path d="M4 9.5h3.2L12 5.5v13l-4.8-4H4z"/><path d="M16 12h5M18.5 9.5v5"/>'),
    screenshot: G('<path d="M4 8V5.5C4 4.7 4.7 4 5.5 4H8M16 4h2.5c.8 0 1.5.7 1.5 1.5V8M20 16v2.5c0 .8-.7 1.5-1.5 1.5H16M8 20H5.5C4.7 20 4 19.3 4 18.5V16"/><circle cx="12" cy="12" r="2.6"/>'),
    globe: G('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.7 3.8 5.7 3.8 9s-1.3 6.3-3.8 9c-2.5-2.7-3.8-5.7-3.8-9S9.5 5.7 12 3z"/>'),
    music: G('<path d="M9 18V5.5l11-2V16"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/>'),
    play: G('<path d="M7 5.5v13c0 .6.7 1 1.2.6l10-6.5c.5-.3.5-1 0-1.3l-10-6.5c-.5-.3-1.2 0-1.2.7z"/>'),
    folder: G('<path d="M3 7.5C3 6.7 3.7 6 4.5 6H9l2 2.2h8.5c.8 0 1.5.7 1.5 1.5V17.5c0 .8-.7 1.5-1.5 1.5h-15C3.7 19 3 18.3 3 17.5z"/>'),
    mail: G('<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3.5 6.5 12 13l8.5-6.5"/>'),
    chat: G('<path d="M20 15a2 2 0 0 1-2 2H8l-4 3.5V6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2z"/>'),
    code: G('<path d="M8.5 7 3.5 12l5 5M15.5 7l5 5-5 5M13.5 4.5l-3 15"/>'),
    terminal: G('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3 3-3 3M12.5 15H17"/>'),
    camera: G('<path d="M4 8h3l1.6-2.5h6.8L17 8h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/>'),
    settings: G('<circle cx="12" cy="12" r="3"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/>'),
    lock: G('<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>'),
    star: G('<path d="m12 3.5 2.6 5.3 5.8.8-4.2 4.1 1 5.8L12 16.8l-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/>'),
    bolt: G('<path d="M13 2.5 4.5 13.5H12L11 21.5l8.5-11H12z"/>'),
    heart: G('<path d="M12 20s-7.5-4.6-7.5-10A4.3 4.3 0 0 1 12 7.4 4.3 4.3 0 0 1 19.5 10c0 5.4-7.5 10-7.5 10z"/>')
  };
  /* returns inner HTML for an icon id: brand logo, uploaded image, line glyph, or the label's first letter */
  window.jarvisIcon = function (icon) {
    if (window.JARVIS_BRANDS.indexOf(icon) >= 0) return '<img alt="" src="/icons/' + icon + (window.JARVIS_PNG.indexOf(icon) >= 0 ? '.png' : '.svg') + '">';
    if (/^custom-[\w.-]+$/.test(icon || '')) return '<img alt="" src="/icons/' + icon + '">';
    if (window.JARVIS_GLYPHS[icon]) return window.JARVIS_GLYPHS[icon];
    return '<span class="letter"></span>';
  };
})();
