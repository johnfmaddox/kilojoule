/* A walkthrough shown in a frame, <iframe class="kj-walkthrough">, says how
   tall its page is each time the step changes (kilojoule/walkthrough/player.html).
   This makes the frame that tall, so a step is never cut off or scrolled
   inside the frame. The front page and docs/walkthroughs.md use it. */
window.addEventListener("message", (event) => {
  if (!event.data || !event.data.kjWalkthrough) return;
  for (const frame of document.querySelectorAll("iframe.kj-walkthrough")) {
    if (frame.contentWindow === event.source) frame.style.height = event.data.height + "px";
  }
});
