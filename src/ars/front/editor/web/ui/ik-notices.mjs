// Background IK quality notices from the accepted TCP goal (worker `warnings`, see world/robots/INTERFACES.md).
// Non-modal: a toast and an event-log line only when a target's warning set changes; never blocks input.
const TEXT = {
  residual: w => `IK does not fully reach the target (position ${(w.position_error_m * 1000).toFixed(1)} mm / rotation ${w.orientation_error_rad.toFixed(3)} rad); the closest solution is used`,
  configuration_switch_avoided: w => `Reaching the target needs another arm configuration (joint jump ${w.joint_jump_rad.toFixed(2)} rad); the continuous solution is kept`,
  self_collision: () => 'The IK solution has a self-collision',
  objective_fallback: w => `The custom IK objective failed; back to the default objective (${w.reason})`,
  budget_exhausted: () => 'IK time budget used up before all restarts were tried',
};

export function ikWarningText(goal) {
  return (goal?.warnings || []).filter(w => TEXT[w.code]).map(w => TEXT[w.code](w)).join('; ');
}

export class IkNotices {
  constructor(emit) { this.emit = emit; this.codes = new Map(); }
  // Returns {codes, text} for the inspector; emits only on a change of the warning set for this target.
  observe(key, label, goal) {
    const codes = (goal?.warnings || []).map(w => w.code).join(',');
    const before = this.codes.get(key) ?? '';
    this.codes.set(key, codes);
    const text = ikWarningText(goal);
    if (codes !== before) {
      if (codes) this.emit('warn', `${label}: ${text}`);
      else if (before && goal) this.emit('info', `${label}: IK reaches the target`);
    }
    return {codes, text};
  }
  reset() { this.codes.clear(); }
}
