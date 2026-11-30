"""Session 18 homework - solution sketch: a reusable guard object for any agent loop."""


class AgentGuard:
    def __init__(self, max_tokens=50_000, max_steps=20):
        self.max_tokens, self.max_steps = max_tokens, max_steps
        self.tokens, self.steps, self.seen = 0, 0, set()

    def check(self, tokens_used, tool_calls):
        """Call once per step with tokens used this step and a list of (name, args) tuples."""
        self.steps += 1
        self.tokens += tokens_used
        if self.tokens > self.max_tokens:
            raise RuntimeError(f"Token budget exceeded ({self.tokens})")
        if self.steps > self.max_steps:
            raise RuntimeError("Step limit reached")
        for name, args in tool_calls:
            key = (name, str(sorted(dict(args).items())))
            if key in self.seen:
                raise RuntimeError(f"Repeated identical call: {name}")
            self.seen.add(key)


if __name__ == "__main__":
    g = AgentGuard(max_tokens=100)
    g.check(40, [("search", {"q": "slm"})])
    try:
        g.check(10, [("search", {"q": "slm"})])
    except RuntimeError as e:
        print("Guard stopped the agent:", e)
