// The popconui icons the site's scripts use (https://aeivrix.github.io/popconui, MIT).
const BODIES = {
  left: '<g class="pc pc-left"><path d="M19.5 12h-15"/><path d="m10.5 6-6 6 6 6"/></g>',
  right: '<g class="pc pc-right"><path d="M4.5 12h15"/><path d="m13.5 6 6 6-6 6"/></g>',
  reset: '<g class="pc pc-spin"><path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.5 4v4h-4"/></g>',
  download: '<g class="pc pc-down"><path d="M12 3.5v11"/><path d="m7.5 10 4.5 4.5 4.5-4.5"/></g><path d="M4.5 16v2.5a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V16"/>',
  zoomIn: '<g class="pc pc-look"><circle cx="10.5" cy="10.5" r="5.5"/><path d="m14.5 14.5 5 5M10.5 8.5v4M8.5 10.5h4"/></g>',
  zoomOut: '<g class="pc pc-look"><circle cx="10.5" cy="10.5" r="5.5"/><path d="m14.5 14.5 5 5M8.5 10.5h4"/></g>',
  external: '<path d="M18 13.5V18a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 5 18V8a1.5 1.5 0 0 1 1.5-1.5H11"/><g class="pc pc-fly"><path d="M14.5 4.5h5v5"/><path d="m19.5 4.5-8 8"/></g>',
};

export const icon = (name, size = 18) =>
  `<span class="popcon"><svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${BODIES[name]}</svg></span>`;
