import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../client";

describe("API client session token handling", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.head.innerHTML = "";
  });

  it("attaches X-Eval-Studio-Token on mutating requests and omits it on GET", async () => {
    const meta = document.createElement("meta");
    meta.setAttribute("name", "eval-studio-token");
    meta.setAttribute("content", "tok_test_abc123");
    document.head.appendChild(meta);

    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(
        new Response(JSON.stringify({ status: "ok", version: "0.1.0", pdf_available: false, static_ready: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    );
    vi.stubGlobal("fetch", fetchMock);

    await api.getHealth();
    const getHeaders = new Headers(fetchMock.mock.calls[0]?.[1]?.headers as HeadersInit);
    expect(getHeaders.get("X-Eval-Studio-Token")).toBeNull();

    await api.verifyReceipt("r1");
    const postHeaders = new Headers(fetchMock.mock.calls[1]?.[1]?.headers as HeadersInit);
    expect(postHeaders.get("X-Eval-Studio-Token")).toBe("tok_test_abc123");
  });
});
