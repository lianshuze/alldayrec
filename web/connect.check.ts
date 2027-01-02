// Render Connect with the same writable server in a browser and the app's WebView.
import assert from "node:assert/strict";
import { createServer } from "vite-plus";
import { createMemoryHistory, createRouter } from "vue-router";
import { compilePage, node, renderer, text } from "./checkPage.ts";

Object.assign(globalThis, {
  location: new URL("https://example.test/connect"),
  document: { cookie: "" },
  fetch: async (input: string) => Response.json(
    input.startsWith("/api/app-setup") ? { token: "ta", can_rotate_token: true } :
    input.startsWith("/api/addresses") ? { addresses: [] } : [],
  ),
});
const server = await createServer({
  configFile: false,
  server: { middlewareMode: true },
  plugins: [{
    name: "check-connect",
    transform(source, id) {
      if (!id.endsWith(".vue")) return;
      return id.endsWith("/pages/Connect.vue") ? compilePage(source, id) : "export default { render: () => null }";
    },
  }],
});
try {
  const { default: Connect } = await server.ssrLoadModule("/src/pages/Connect.vue");
  const { i18n, t } = await server.ssrLoadModule("/src/i18n.ts");
  for (const ourApp of [false, true]) {
    const userAgent = ourApp ? "AllDayRecApp/1.9.0 (ios)" : "Mozilla/5.0";
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: { userAgent } });
    const router = createRouter({ history: createMemoryHistory(), routes: [{ path: "/connect", alias: "/live", component: Connect }] });
    await router.push("/connect");
    const root = node("root");
    const app = renderer.createApp(Connect).use(router).use(i18n);
    app.mount(root);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.ok(text(root).includes(t("connect.copyToken")));
    assert.equal(text(root).includes(t("connect.rotateToken")), !ourApp);
    assert.equal(text(root).includes(t("connect.rotateSafe")), !ourApp);
    app.unmount();
  }
} finally {
  await server.close();
}
