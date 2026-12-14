import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BrandLogo } from "../BrandLogo";
import { MiniSparkline, RadialGauge, VisualMetricBar } from "../GraphicalGauges";

describe("BrandLogo & GraphicalGauges", () => {
  it("renders BrandLogo with wordmark by default and accessible img role when icon-only", () => {
    const { rerender, container } = render(<BrandLogo size={36} />);
    expect(screen.getByText("Evaluation Studio")).toBeInTheDocument();
    expect(container.querySelector("svg")).toHaveAttribute("aria-hidden", "true");

    rerender(<BrandLogo size={42} showWordmark={false} />);
    expect(screen.queryByText("Evaluation Studio")).not.toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Evaluation Studio" })).toBeInTheDocument();
  });

  it("assigns unique SVG gradient IDs across multiple BrandLogo instances", () => {
    const { container } = render(
      <div>
        <BrandLogo size={28} />
        <BrandLogo size={36} showWordmark={false} />
      </div>
    );
    const gradients = Array.from(container.querySelectorAll("linearGradient"));
    const ids = gradients.map((g) => g.getAttribute("id")).filter(Boolean);
    expect(ids.length).toBeGreaterThanOrEqual(8);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("renders RadialGauge with tabular readout and clamps out-of-range values", () => {
    render(
      <RadialGauge
        value={145}
        max={100}
        label="Safety Gate Pass Rate"
        sublabel="3/3 clear"
        tone="emerald"
      />
    );
    expect(screen.getByRole("img", { name: "Safety Gate Pass Rate: 100%" })).toBeInTheDocument();
    expect(screen.getByText("100%")).toBeInTheDocument();
    expect(screen.getByText("3/3 clear")).toBeInTheDocument();
  });

  it("renders MiniSparkline safely for empty, single-point, and multi-point arrays", () => {
    const { rerender } = render(<MiniSparkline values={[]} label="Empty trend" />);
    expect(screen.getByRole("img", { name: "Empty trend: no data" })).toBeInTheDocument();

    rerender(<MiniSparkline values={[0.82]} label="Single trend" />);
    expect(screen.getByRole("img", { name: "Single trend: 1 point(s)" })).toBeInTheDocument();

    rerender(<MiniSparkline values={[0.65, 0.72, 0.88]} label="Multi trend" />);
    expect(screen.getByRole("img", { name: "Multi trend: 3 point(s)" })).toBeInTheDocument();
  });

  it("renders VisualMetricBar with accessible label and legend counts", () => {
    render(
      <VisualMetricBar
        label="Outcome mix"
        segments={[
          { key: "pass", label: "Pass", value: 12, tone: "emerald" },
          { key: "fail", label: "Fail", value: 3, tone: "rose" },
        ]}
      />
    );
    expect(screen.getByRole("img", { name: "Outcome mix: Pass 12, Fail 3" })).toBeInTheDocument();
    expect(screen.getByText("12")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
  });
});
