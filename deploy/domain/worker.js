// Sends visionbench.leoalavi.dev to the live demo. The path and query are kept.
const DEMO = "https://mrpouyaalavi-cifar-10-image-classification.hf.space";

export default {
  fetch(request) {
    const { pathname, search } = new URL(request.url);
    return Response.redirect(DEMO + pathname + search, 302);
  },
};
