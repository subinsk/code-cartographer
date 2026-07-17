from pathlib import Path

from src.agent.loop import AgentLoop
from src.agent.reflect import Planner, Reflector
from src.agent.router import Router
from src.common.types import Chunk, RetrievalResult
from src.generate.onboarding import OnboardingGenerator
from src.generate.synthesize import Synthesizer
from src.index.graph import build_graph
from src.ingest.pipeline import ingest_path
from src.llm.fake import FakeLLM

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


class StubRetriever:
    def __init__(self, batches):
        self.batches = batches
        self.calls = 0

    def retrieve(self, query, budget):
        chunks = self.batches[min(self.calls, len(self.batches) - 1)]
        self.calls += 1
        return RetrievalResult(chunks=list(chunks))


def _c(cid, name, text="def x(): pass"):
    return Chunk("app.py", 10, 20, "python", text, "b", symbol_name=name, id=cid)


def test_router_classifies_and_sets_hop_budget():
    r = Router(FakeLLM(lambda m, msgs: "architectural"))
    route = r.route("How does the whole system fit together?")
    assert route.query_type == "architectural"
    assert route.hop_budget >= 1
    assert route.decompose


def test_router_falls_back_on_garbage():
    r = Router(FakeLLM(lambda m, msgs: "banana"))
    assert r.route("q").query_type == "factual"


def test_planner_decomposes_when_asked():
    llm = FakeLLM(lambda m, msgs: "where is routing\nhow are rules matched\nwhat calls dispatch")
    subs = Planner(llm).plan("how does routing work?", decompose=True)
    assert len(subs) == 3


def test_planner_atomic_when_not_decomposing():
    subs = Planner(FakeLLM()).plan("q", decompose=False)
    assert subs == ["q"]


def test_reflector_parses_sufficient_and_gap():
    suf = Reflector(FakeLLM(lambda m, msgs: "SUFFICIENT")).reflect("q", [_c("1", "a")])
    assert suf.sufficient
    gap = Reflector(FakeLLM(lambda m, msgs: "GAP: need the config loader")).reflect("q", [_c("1", "a")])
    assert not gap.sufficient and "config loader" in gap.gap_query


def _responder_factory(reflect_script, query_type="factual"):
    calls = {"reflect": 0}

    def responder(model, msgs):
        text = " ".join(m.content for m in msgs)
        if "Classify" in text:
            return query_type
        if "sub-queries" in text:
            return "q"
        if "SUFFICIENT" in text or "GAP" in text:
            i = calls["reflect"]
            calls["reflect"] += 1
            return reflect_script[min(i, len(reflect_script) - 1)]
        return "top_level adds numbers [app.py:10-20]."

    return responder


def test_loop_terminates_when_sufficient():
    llm = FakeLLM(_responder_factory(["SUFFICIENT"]))
    retr = StubRetriever([[_c("1", "top_level")]])
    loop = AgentLoop(llm, retr, Synthesizer(llm, model="fake-70b"))
    ans = loop.run("what does top_level do?")
    assert ans.trace["agent"]["stop_reason"] == "sufficient"
    assert ans.trace["agent"]["hops"] == 0


def test_loop_does_another_hop_then_stops():
    llm = FakeLLM(_responder_factory(["GAP: need helper", "SUFFICIENT"], query_type="architectural"))
    retr = StubRetriever([[_c("1", "top_level")], [_c("2", "helper")]])
    loop = AgentLoop(llm, retr, Synthesizer(llm, model="fake-70b"))
    ans = loop.run("how does it work?")
    agent = ans.trace["agent"]
    assert agent["hops"] == 1
    assert agent["stop_reason"] == "sufficient"
    assert len(agent["retrieved_chunk_ids"]) == 2


def test_loop_no_progress_detection():
    llm = FakeLLM(_responder_factory(["GAP: more", "GAP: more", "GAP: more"]))
    retr = StubRetriever([[_c("1", "top_level")]])
    loop = AgentLoop(llm, retr, Synthesizer(llm, model="fake-70b"))
    ans = loop.run("q?")
    assert ans.trace["agent"]["stop_reason"] == "no_progress"


def test_loop_respects_hop_cap():
    batches = [[_c(str(i), f"s{i}")] for i in range(10)]
    llm = FakeLLM(_responder_factory(["GAP: x"] * 10))
    retr = StubRetriever(batches)
    loop = AgentLoop(llm, retr, Synthesizer(llm, model="fake-70b"))
    ans = loop.run("q?")
    agent = ans.trace["agent"]
    assert agent["stop_reason"] == "hop_cap"
    assert agent["hops"] == agent["hop_budget"]


def test_reflection_disabled_is_single_pass():
    llm = FakeLLM(_responder_factory(["SUFFICIENT"]))
    retr = StubRetriever([[_c("1", "top_level")]])
    loop = AgentLoop(llm, retr, Synthesizer(llm, model="fake-70b"), reflection_enabled=False)
    ans = loop.run("q?")
    assert ans.trace["agent"]["stop_reason"] == "reflection_disabled"
    assert retr.calls == 1


def test_onboarding_path_is_ordered_and_cited(tmp_path):
    graph = build_graph(ingest_path(FIXTURE), path=str(tmp_path))
    path = OnboardingGenerator(graph).generate("new backend dev")
    assert path.steps
    assert path.steps[0].order == 0
    for s in path.steps:
        assert ":" in s.citation and "-" in s.citation
        assert s.why
    assert "Entry point" in path.steps[0].why
