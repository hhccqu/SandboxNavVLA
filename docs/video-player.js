const videoParts = {"duration":269.939887,"segments":[{"src":"assets/video-five-sec/segment-000.mp4","start":0,"duration":5.02322},{"src":"assets/video-five-sec/segment-001.mp4","start":5.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-002.mp4","start":10.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-003.mp4","start":15.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-004.mp4","start":20.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-005.mp4","start":25.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-006.mp4","start":30.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-007.mp4","start":35.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-008.mp4","start":40.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-009.mp4","start":45.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-010.mp4","start":50.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-011.mp4","start":55.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-012.mp4","start":60.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-013.mp4","start":65.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-014.mp4","start":70.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-015.mp4","start":75.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-016.mp4","start":80.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-017.mp4","start":85.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-018.mp4","start":90.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-019.mp4","start":95.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-020.mp4","start":100.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-021.mp4","start":105.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-022.mp4","start":110.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-023.mp4","start":115.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-024.mp4","start":120.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-025.mp4","start":125.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-026.mp4","start":130.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-027.mp4","start":135.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-028.mp4","start":140.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-029.mp4","start":145.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-030.mp4","start":150.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-031.mp4","start":155.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-032.mp4","start":160.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-033.mp4","start":165.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-034.mp4","start":170.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-035.mp4","start":175.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-036.mp4","start":180.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-037.mp4","start":185.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-038.mp4","start":190.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-039.mp4","start":195.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-040.mp4","start":200.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-041.mp4","start":205.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-042.mp4","start":210.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-043.mp4","start":215.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-044.mp4","start":220.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-045.mp4","start":225.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-046.mp4","start":230.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-047.mp4","start":235.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-048.mp4","start":240.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-049.mp4","start":245.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-050.mp4","start":250.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-051.mp4","start":255.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-052.mp4","start":260.02322,"duration":5.0},{"src":"assets/video-five-sec/segment-053.mp4","start":265.02322,"duration":4.916667}]};

(function () {
  const video = document.getElementById('demo-video');
  const bar = document.getElementById('full-progress');
  const label = document.getElementById('full-time');
  const timeline = document.getElementById('full-timeline');
  const parts = videoParts.segments;
  let index = 0;
  let scrubbing = false;
  let nextLoad = 0;
  function format(seconds) {
    const time = Math.max(0, Math.floor(seconds));
    return Math.floor(time / 60) + ':' + String(time % 60).padStart(2, '0');
  }
  function update(seconds) {
    const t = Math.max(0, Math.min(videoParts.duration, seconds));
    if (!scrubbing) bar.value = String(t);
    label.textContent = format(t) + ' / ' + format(Math.round(videoParts.duration));
  }
  function switchPart(i, offset, play) {
    const id = ++nextLoad;
    index = i;
    video.src = parts[i].src;
    video.addEventListener('loadedmetadata', function ready() {
      if (id !== nextLoad) return;
      if (offset > 0) video.currentTime = Math.min(offset, Math.max(0, video.duration - 0.05));
      if (play) video.play().catch(function () {});
    }, {once:true});
    video.load();
  }
  video.addEventListener('timeupdate', function () { update(parts[index].start + video.currentTime); });
  video.addEventListener('ended', function () {
    if (index + 1 < parts.length) switchPart(index + 1, 0, true);
    else update(videoParts.duration);
  });
  bar.max = String(videoParts.duration);
  bar.addEventListener('input', function () { scrubbing = true; update(Number(bar.value)); });
  bar.addEventListener('change', function () {
    const position = Math.min(Number(bar.value), videoParts.duration - 0.05);
    let target = parts.length - 1;
    for (let i = 0; i < parts.length; i++) {
      if (position < parts[i].start + parts[i].duration) { target = i; break; }
    }
    const offset = 0; // Snap to a short segment boundary; the host does not support byte ranges.
    const playing = !video.paused;
    scrubbing = false;
    update(parts[target].start);
    if (target === index) switchPart(target, 0, playing);
    else switchPart(target, offset, playing);
  });
  timeline.hidden = false;
  update(0);
}());
