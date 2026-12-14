import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { InteractiveEvalLoop, type EvalLoopMetrics } from "../InteractiveEvalLoop";

const SAMPLE_METRICS: EvalLoopMetrics = {
  endpointsCount: 2,
  tasksCount: 5,
  papersCount: 3,
  activeRunsCount: 1,
  recentRunsCount: 7,
  pendingSplitsCount: 4,
  safetyAlertCount: 1,
  bestScore: 0.875,
  bestMetricName: "exact_match",
  runGroupsCount: 3,
};

describe("InteractiveEvalLoop", () => {
  it("navigates to each stage route on node click and triggers Quick Compare from Center Hub", () => {
    const onNavigate = vi.fn();
    render(<InteractiveEvalLoop metrics={SAMPLE_METRICS} onNavigate={onNavigate} />);

    // Center Hub Quick Compare when idle
    fireEvent.click(
      screen.getByRole("button", { name: /Launch Quick Compare from evaluation loop center hub/i })
    );
    expect(onNavigate).toHaveBeenCalledWith("/run?mode=quick");

    // Click each of the 5 orbital nodes (desktop DOM)
    fireEvent.click(screen.getAllByRole("button", { name: /Connect/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/settings");

    fireEvent.click(screen.getAllByRole("button", { name: /Curate & Compile/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/tests");

    fireEvent.click(screen.getAllByRole("button", { name: /^Papers$/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/papers");

    fireEvent.click(screen.getAllByRole("button", { name: /Run & Ablate/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/run");

    fireEvent.click(screen.getAllByRole("button", { name: /Diagnose & Review/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/receipts");

    fireEvent.click(screen.getAllByRole("button", { name: /Analyze & Ship/i })[0]!);
    expect(onNavigate).toHaveBeenCalledWith("/compare");
  });

  it("updates the Center Hub preview readout when hovering or focusing an orbital node", () => {
    const onNavigate = vi.fn();
    render(<InteractiveEvalLoop metrics={SAMPLE_METRICS} onNavigate={onNavigate} />);

    expect(screen.getAllByText("Closed-Loop Eval").length).toBeGreaterThanOrEqual(1);

    const diagnoseBtn = screen.getAllByRole("button", { name: /Diagnose & Review/i })[0]!;
    fireEvent.mouseEnter(diagnoseBtn);

    expect(screen.getByText("Stage 4 of 5")).toBeInTheDocument();
    expect(screen.getByText(/Click node: Inspect receipts/i)).toBeInTheDocument();

    fireEvent.mouseLeave(diagnoseBtn);
    expect(screen.getAllByText("Closed-Loop Eval").length).toBeGreaterThanOrEqual(1);
  });
});
