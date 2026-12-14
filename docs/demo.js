// The anonymous host serves large MP4s without ranges and sandboxes the page
// under an opaque origin. Use classic scripts to load indexed fMP4 data there.
(() => {
  const video = document.getElementById('demo-video');
  const fullFile = video.src;
  const mime = 'video/mp4; codecs="avc1.4d402a,mp4a.40.2"';
  const duration = 269.939941;
  const count = 22;
  const start = i => i === 0 ? 0 : 12.5 * i + 0.023275;
  if (window.origin !== 'null' || location.protocol === 'file:' ||
      !window.MediaSource || !MediaSource.isTypeSupported(mime)) {
    video.preload = 'metadata';
    return;
  }

  const media = new MediaSource();
  const url = URL.createObjectURL(media);
  let buffer, pending, appending, stopped = false;
  const loaded = new Set();
  function fallback() {
    if (stopped) return;
    stopped = true;
    const resume = !video.paused;
    pending?.remove();
    URL.revokeObjectURL(url);
    video.src = fullFile;
    video.preload = 'metadata';
    if (resume) video.play().catch(() => {});
  }
  function pump() {
    if (stopped || !buffer || buffer.updating || pending || appending != null) return;
    const t = video.currentTime;
    // Load the preceding keyframe too when audio and video straddle a boundary.
    const first = Math.max(0, Math.floor((t - 0.06) / 12.5));
    for (let i = first; i < count && start(i) <= t + 18; i++) {
      if (loaded.has(i)) continue;
      const script = document.createElement('script');
      script.src = 'assets/stream/part-' + i + '.js';
      script.onerror = fallback;
      script.onload = () => { if (pending === script) fallback(); };
      pending = script;
      document.head.append(script);
      return;
    }
    if (loaded.has(count - 1) && media.readyState === 'open') media.endOfStream();
  }
  window.sandboxMedia = (index, encoded) => {
    if (stopped || !pending || document.currentScript !== pending) return;
    pending.remove();
    pending = null;
    try {
      const binary = atob(encoded);
      const bytes = new Uint8Array(binary.length);
      for (let j = 0; j < bytes.length; j++) bytes[j] = binary.charCodeAt(j);
      appending = index;
      buffer.appendBuffer(bytes);
    } catch { fallback(); }
  };
  media.addEventListener('sourceopen', () => {
    try {
      buffer = media.addSourceBuffer(mime);
      media.duration = duration;
      buffer.addEventListener('error', fallback);
      buffer.addEventListener('updateend', () => {
        loaded.add(appending);
        appending = null;
        pump();
      });
      video.addEventListener('seeking', pump);
      video.addEventListener('timeupdate', pump);
      pump();
    } catch { fallback(); }
  }, {once: true});
  video.addEventListener('error', fallback, {once: true});
  video.src = url;
  video.preload = 'metadata';
})();
