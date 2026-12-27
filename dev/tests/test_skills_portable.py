import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_ROOT = REPO_ROOT
SKILLS_DIR = BUNDLE_ROOT / "skills"
EXPECTED_SKILLS = ["llm-sizing", "vastai-deploy", "vastai-manage"]

FORBIDDEN_PHRASES = [
    "CLAUDE_PLUGIN_ROOT", "Bash tool", "Read tool", "Write tool", "Edit tool",
    "claude code", "opencode", "the Task tool",
]

ABSOLUTE_DEVELOPER_PATH_RE = re.compile(
    r"(?<![\w.])(?:/(?:Users|home|Volumes)/|[A-Za-z]:[\\/])"
)


def skill_files():
    for name in EXPECTED_SKILLS:
        yield SKILLS_DIR / name / "SKILL.md"


def all_skill_files():
    return sorted(SKILLS_DIR.glob("*/SKILL.md"))


def skill_text_files():
    return sorted(path for path in SKILLS_DIR.rglob("*") if path.is_file())


def read_text(path):
    return path.read_text(encoding="utf-8")


def skill_body(path):
    text = read_text(path)
    match = re.match(r"\A---\n(?P<frontmatter>.*?)\n---\n(?P<body>.*)\Z", text, re.DOTALL)
    assert match, "{} has no YAML frontmatter".format(path)
    return match.group("body")


def test_skill_bundle_contains_expected_skills():
    for path in skill_files():
        assert path.is_file(), "missing skill file: {}".format(path)


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_frontmatter_has_only_name_and_description(path):
    text = read_text(path)
    match = re.match(r"\A---\n(?P<frontmatter>.*?)\n---\n", text, re.DOTALL)
    assert match, "{} has no YAML frontmatter".format(path)
    frontmatter = match.group("frontmatter")
    keys = re.findall(r"^\s*([A-Za-z_-]+):", frontmatter, flags=re.MULTILINE)
    assert keys == ["name", "description"], keys
    assert re.search(
        r"^name:\s*{}\s*$".format(re.escape(path.parent.name)),
        frontmatter,
        flags=re.MULTILINE,
    )


def test_no_harness_identifiers_anywhere_under_skills():
    for path in skill_text_files():
        text = path.read_bytes().decode("utf-8", errors="ignore").lower()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase.lower() not in text, "{} mentions {!r}".format(path, phrase)


def test_no_absolute_developer_paths_or_tmp_anywhere_under_skills():
    for path in skill_text_files():
        text = path.read_bytes().decode("utf-8", errors="ignore")
        assert "/tmp" not in text, "{} contains /tmp".format(path)
        match = ABSOLUTE_DEVELOPER_PATH_RE.search(text)
        assert not match, "{} contains absolute developer path {!r}".format(
            path, match.group(0) if match else ""
        )


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_skill_opens_with_the_script_location_ladder(path):
    body = skill_body(path)
    head = body[:2000]
    assert "VASTAI_LLM_ROOT" in head
    assert "scripts/vastlib/" in head
    assert "python3 --version" in head and "py -3 --version" in head
    assert "3.9" in head

    step_zero = body.index("## Step 0")
    step_one = body.index("## Step 1")
    ladder = body[step_zero:step_one]
    assert ladder.index("VASTAI_LLM_ROOT") < ladder.index("scripts/vastlib/")
    assert ladder.index("scripts/vastlib/") < ladder.index("ask the user")


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_interpreter_resolution_is_ordered_and_commands_use_its_token(path):
    """No bare interpreter/script invocations bypass the resolution ladder."""
    body = skill_body(path)
    ladder, _, rest = body.partition("## Step 1")
    version_checks = [
        ladder.index("python3 --version"),
        ladder.index("python --version"),
        ladder.index("py -3 --version"),
    ]
    assert version_checks == sorted(version_checks)
    assert "first that reports version 3.9 or later" in ladder
    assert "<PY>" in body
    assert not re.search(
        r"(?m)^\s*(?:python3|python|py -3)\s+<BUNDLE>/scripts/",
        rest,
    )


def test_sizing_skill_states_the_grounding_rules():
    text = read_text(SKILLS_DIR / "llm-sizing" / "SKILL.md")
    lowered = text.lower()
    assert "never state a price" in lowered
    assert "live api response" in lowered
    assert "estimate" in lowered
    assert "config.json" in lowered
    assert "model.safetensors.index.json" in lowered
    assert "geometry-derived estimate" in lowered
    assert "param_count_source" in text
    assert "do not answer from memory" in lowered


def test_sizing_skill_describes_one_plan_and_candidate_pricing_workflow():
    text = read_text(SKILLS_DIR / "llm-sizing" / "SKILL.md").lower()
    assert "up to three candidate configurations" in text
    assert "memory headroom" in text
    assert "estimated throughput" in text
    assert "recommended configuration" in text
    assert "deploy-plan.json" in text
    assert "find_offers.py" in text
    assert "different `--quant` or `--context`" in text
    assert "resulting plan" in text


def test_deploy_skill_requires_explicit_approval_before_creating():
    text = (SKILLS_DIR / "vastai-deploy" / "SKILL.md").read_text(encoding="utf-8")
    lowered = text.lower()
    assert "never create an instance without explicit user approval" in lowered
    assert "--dry-run" in text
    assert "--yes" in text


def test_deploy_skill_states_the_plain_http_caveat():
    text = (SKILLS_DIR / "vastai-deploy" / "SKILL.md").read_text(encoding="utf-8")
    assert "plain HTTP" in text
    # deploy.py builds the tunnel command from the instance's real ssh_host/ssh_port
    # (Task 7); the skill tells the operator to copy it from the report rather than
    # hand-typing one, so no literal `ssh -N -L ...` command is hardcoded here.
    assert "ssh -L" in text
    assert "deployment report" in text


def test_manage_skill_never_auto_destroys():
    text = (SKILLS_DIR / "vastai-manage" / "SKILL.md").read_text(encoding="utf-8").lower()
    assert "never destroy anything without explicit confirmation" in text
    assert "warnings only" in text


def test_connect_recipes_cover_the_required_consumers():
    text = (SKILLS_DIR / "vastai-manage" / "references" / "connect-recipes.md").read_text(
        encoding="utf-8")
    for consumer in ["OpenAI Python", "OpenAI JS", "curl", "Cline", "Continue", "Zed",
                     "Aider", "LangChain", "OpenWebUI", "LiteLLM"]:
        assert consumer in text


def test_every_env_var_example_has_three_dialects():
    text = (SKILLS_DIR / "vastai-manage" / "references" / "connect-recipes.md").read_text(
        encoding="utf-8")
    posix = text.count("export OPENAI_BASE_URL")
    powershell = text.count('$env:OPENAI_BASE_URL')
    cmd = text.count("set OPENAI_BASE_URL")
    assert posix >= 1 and powershell >= 1 and cmd >= 1
    assert posix == powershell == cmd


def test_connect_recipes_document_the_anthropic_api_caveat():
    text = (SKILLS_DIR / "vastai-manage" / "references" / "connect-recipes.md").read_text(
        encoding="utf-8")
    assert "Messages API" in text
    assert "LiteLLM" in text
    # All three servers answer it natively now; what still breaks is the slash in the name.
    assert "/v1/messages" in text
    assert "model name containing `/`" in text


def test_troubleshooting_reference_covers_the_known_failures():
    text = read_text(SKILLS_DIR / "vastai-deploy" / "references" / "troubleshooting.md").lower()
    for topic in ["out of memory", "401", "direct port", "head", "disk", "image pull"]:
        assert topic in text


def test_gpu_catalog_reference_contains_no_prices():
    text = read_text(SKILLS_DIR / "llm-sizing" / "references" / "gpu-catalog.md")
    assert "$" not in text
    assert "/hr" not in text


def test_deploy_skill_passes_the_all_in_projection_to_preflight():
    text = (SKILLS_DIR / "vastai-deploy" / "SKILL.md").read_text(encoding="utf-8")
    assert "--projected-transfer-usd" in text
    assert "transfer_usd_once" in text


def test_sizing_skill_documents_the_gpu_count_control():
    text = read_text(SKILLS_DIR / "llm-sizing" / "SKILL.md")
    assert "--max-gpus" in text


def test_no_skill_or_script_still_calls_the_field_candidates():
    for path in list(skill_text_files()) + sorted(
            (BUNDLE_ROOT / "scripts").rglob("*.py")):
        assert '"candidates"' not in read_text(path), path
        assert "gpu.candidates" not in read_text(path), path


def test_deploy_skill_says_reference_gpus_is_not_a_filter():
    text = (SKILLS_DIR / "vastai-deploy" / "SKILL.md").read_text(encoding="utf-8")
    assert "reference_gpus" in text
    assert "not sent to the offer search" in text


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_bundle_root_ladder_has_four_steps_in_order(path):
    body = skill_body(path)
    ladder = body[body.index("## Step 0"):body.index("## Step 1")]
    env = ladder.index("VASTAI_LLM_ROOT")
    walk = ladder.index("walk upward")
    glob = ladder.index("*/scripts/vastlib/")
    ask = ladder.index("ask the user")
    assert env < walk < glob < ask, ladder


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_the_downward_glob_covers_the_split_install_layout(path):
    ladder = skill_body(path)
    ladder = ladder[ladder.index("## Step 0"):ladder.index("## Step 1")]
    assert ".claude/*/scripts/vastlib/" in ladder
    # Several matches must be disambiguated by asking, never by a silent pick.
    assert "more than one" in ladder or "several" in ladder
    assert "list" in ladder.lower()


@pytest.mark.parametrize("path", all_skill_files(), ids=lambda path: path.parent.name)
def test_the_env_var_is_named_as_the_answer_for_split_installs(path):
    ladder = skill_body(path)
    ladder = ladder[ladder.index("## Step 0"):ladder.index("## Step 1")]
    assert "split" in ladder.lower()


def test_readme_documents_the_env_var_for_the_split_layout():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "VASTAI_LLM_ROOT" in text
    assert "split" in text.lower()


def _resolve_root(start, env=None):
    """The four-step ladder, implemented exactly as the SKILL.md files describe it.

    Mirrors the documented procedure so the documentation and this test cannot drift:
    if this function needs a step the skills do not state, the skills are wrong.
    """
    if env:
        return [Path(env)]
    visited = []
    current = Path(start).resolve()
    # Stop the walk at the filesystem root without searching inside it -- the
    # documented boundary (SKILL.md step 2). ``current.parent == current`` is
    # true only at the filesystem root, so the loop never appends it to
    # ``visited`` and step 3 below never globs inside it.
    while current.parent != current:
        visited.append(current)
        if (current / "scripts" / "vastlib").is_dir():
            return [current]
        current = current.parent
    matches = []
    for directory in visited:
        for pattern in ("*/scripts/vastlib", ".claude/*/scripts/vastlib"):
            for hit in sorted(directory.glob(pattern)):
                root = hit.parent.parent
                if root not in matches:
                    matches.append(root)
    return matches


def test_a_single_tree_layout_resolves_by_walking_up(tmp_path):
    root = tmp_path / "bundle"
    (root / "scripts" / "vastlib").mkdir(parents=True)
    start = root / "skills" / "llm-sizing"
    start.mkdir(parents=True)
    assert _resolve_root(start) == [root]


def test_a_split_layout_resolves_by_the_downward_glob(tmp_path):
    claude = tmp_path / ".claude"
    start = claude / "skills" / "llm-sizing"
    start.mkdir(parents=True)
    root = claude / "vastaiagent-skill"
    (root / "scripts" / "vastlib").mkdir(parents=True)
    assert _resolve_root(start) == [root]


def test_two_matching_candidates_are_both_returned_for_the_agent_to_ask_about(tmp_path):
    claude = tmp_path / ".claude"
    start = claude / "skills" / "llm-sizing"
    start.mkdir(parents=True)
    for name in ("vastaiagent-skill", "vastaiagent-skill-old"):
        (claude / name / "scripts" / "vastlib").mkdir(parents=True)
    assert len(_resolve_root(start)) == 2


def test_the_walk_stops_at_the_filesystem_root_when_nothing_matches(tmp_path):
    # scripts/vastlib exists nowhere on this tree, so a literal reading of the
    # ladder that never bounds the walk would keep going past tmp_path all the
    # way to the real filesystem root. The documented boundary (SKILL.md step 2)
    # says to stop there instead of searching inside it.
    start = tmp_path / "skills" / "llm-sizing"
    start.mkdir(parents=True)
    assert _resolve_root(start) == []


def test_deploy_skill_reconciles_an_uncertain_create():
    text = read_text(SKILLS_DIR / "vastai-deploy" / "SKILL.md")
    assert "Reconcile the uncertain attempt before you retry it or destroy anything." in text
    assert "An instance you find may be healthy" in text
    assert "it is billing either way, so say so" in text
    assert "Destroying it needs the same explicit approval as creating it" in text
    # A recovered instance has no registry row, and every per-instance entry point in both
    # scripts refuses one: status.py status_one/connect/logs and destroy.py all return
    # "instance {} is not tracked in the registry". The skill may therefore name only the
    # routes that actually work on an untracked instance -- status.py list (missing_locally
    # drift, carrying the live rate) and status.py cost (untracked cost row) -- and must send
    # the teardown to the vast.ai console, which is what destroy.py's own error text says.
    assert "`status.py list` reports it" in text
    assert (
        "as `missing_locally` drift carrying its live $/hr, and `status.py cost` counts it"
    ) in text
    assert "and every form of `destroy.py`) all refuse an instance that has no" in text
    assert "it is watched with `status.py list` and torn down in the" in text
    assert "manage it by hand" not in text
    # The recipe is correct where a registry row exists (deploy.py commits it before
    # wait_for_server), so it must NOT be named as the teardown for a recovered instance.
    assert "run the cleanup recipe the output names" not in text
    # A retried create is a fresh billing instance, so the create branch restates the
    # authorisation just as the destroy paragraph below it does.
    assert "Retry the create" in text
    assert "a retry is a fresh billing instance, possibly" in text
    assert "show that cost and get a clear yes again" in text
    # status.py has required subparsers, so a bare `status.py` exits 2 rather than reporting.
    assert "Run\n`status.py list`" in text
    # The destroy paragraph is scoped to the recovered instance in the second bullet.
    assert "If the recovered instance is to be torn down, that is a separate decision" in text
    assert "`destroy.py --instance <id> --yes`\nrefuses it and says so" in text


def test_deploy_skill_reports_the_wait_from_observed_state():
    text = read_text(SKILLS_DIR / "vastai-deploy" / "SKILL.md")
    assert "a genuinely slow load, not a dead process" not in text
    assert "Report what was actually observed" in text
    assert "Absence of a recognised error is not evidence of progress" in text
    assert "it is renting by the hour while you wait" in text


def test_deploy_skill_gates_cleanup_after_a_failed_verification():
    text = read_text(SKILLS_DIR / "vastai-deploy" / "SKILL.md")
    lowered = text.lower()
    assert "never destroy anything without explicit confirmation" in lowered
    # Pinned to the failure path, not merely present somewhere in the file.
    assert "decision: **never destroy anything without explicit confirmation.**" in text
    assert "It keeps running and keeps billing until it is destroyed" in text
    assert "Show the user what it is, what it has cost so far, and the command" in text
    assert "A failed verification is a reason to look at the logs" in text


def test_deploy_skill_gates_cleanup_after_an_abort():
    # Task 3 replaced "keeps billing until the user runs the `destroy.py ...` command the
    # script printed" with a restatement of the approval. Without this, that regression
    # passes the whole suite.
    text = read_text(SKILLS_DIR / "vastai-deploy" / "SKILL.md")
    assert "An abort never destroys anything." in text
    assert "The instance keeps billing until the user chooses to destroy" in text
    assert "show the cost, and get the same explicit confirmation" in text
    assert "show what it is," in text
    assert "keeps billing until the user runs the" not in text


def test_sizing_skill_separates_catalog_candidates_from_live_prices():
    text = read_text(SKILLS_DIR / "llm-sizing" / "SKILL.md")
    lowered = text.lower()
    assert "never state a price" in lowered
    assert "live api response" in lowered
    assert (
        "A hardware candidate comes from the catalog; a price and an availability "
        "figure come from the live search."
    ) in text
    assert "name the source in the same breath" in text
    assert (
        "Never state a price or an availability figure that did not come from a live API response"
    ) in text


def test_sizing_skill_does_not_send_a_consultation_through_preflight():
    """preflight needs an account and registers an SSH key; sizing needs neither."""
    text = read_text(SKILLS_DIR / "llm-sizing" / "SKILL.md")
    assert "scripts/preflight.py" not in text


def test_deploy_skill_asks_before_the_ssh_key_is_registered():
    text = read_text(SKILLS_DIR / "vastai-deploy" / "SKILL.md")
    step = text[text.index("## Step 1"):text.index("## Step 2")]
    assert step.index("registers their SSH public key") < step.index("scripts/preflight.py")
    assert "get a yes" in step


def test_no_skill_says_an_outbid_instance_is_gone():
    for path in skill_text_files():
        assert "destroyed when outbid" not in read_text(path), path
    text = read_text(SKILLS_DIR / "vastai-manage" / "SKILL.md")
    assert "keeps billing for storage" in text


def test_the_key_handoff_is_documented_and_the_registry_is_off_limits():
    text = read_text(SKILLS_DIR / "vastai-manage" / "SKILL.md")
    assert "--write-env" in text
    assert "deployments.json" in text
    assert "Never open, print or search that file" in text
