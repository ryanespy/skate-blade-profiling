"""Preview generated G-code with the installed gcode-simulator package."""


def simulate_gcode(gcode, settings=None, visualize=True):
    """Estimate and optionally plot explicit absolute XY G0/G1 moves in mm.

    Pass G-code text, not coordinates or a filename. This package previews XY
    motion only; it does not simulate Z depth, arcs, or machine collisions.
    Settings default to the package's example GRBL configuration.
    """
    if gcode is None or (isinstance(gcode, str) and not gcode.strip()):
        print("Simulation skipped: create_tool_path has not generated G-code yet.")
        return None
    if not isinstance(gcode, str):
        raise TypeError("create_tool_path must return G-code as a string for simulation.")

    from gcode_simulator import GCodeSimulator, GrblSettings
    from gcode_simulator.viz import plot_trace

    simulator = GCodeSimulator(settings if settings is not None else GrblSettings(), trace=True)
    time_seconds, bounds = simulator.estimate_time(gcode)
    if len(simulator.trace_nodes) < 2:
        print("Simulation skipped: no supported XY movement was found.")
        return None

    print(f"Estimated XY motion time: {time_seconds:.2f} seconds")
    print(f"Simulated XY bounds: {bounds.width:.2f} x {bounds.height:.2f} mm")
    if visualize:
        print(f"Total trace nodes: {len(simulator.trace_nodes)}")
        for index, node in enumerate(simulator.trace_nodes[:10]):
            try:
                node_text = repr(node)
            except Exception:
                node_text = "<node representation unavailable>"
            move_type = "unknown (trace node does not expose G0/G1)"
            try:
                for field in ("motion", "command", "gcode", "move_type"):
                    value = node.get(field) if isinstance(node, dict) else getattr(node, field, None)
                    if isinstance(value, str) and value.strip().upper() in ("G0", "G00", "G1", "G01"):
                        move_type = "G0 (rapid)" if value.strip().upper() in ("G0", "G00") else "G1 (cutting)"
                        break
            except Exception:
                move_type = "unknown (trace node metadata unavailable)"
            print(f"Trace node [{index}]: {node_text}; move: {move_type}")
        plot_trace(simulator.trace_nodes, bounds)
    return time_seconds, bounds
