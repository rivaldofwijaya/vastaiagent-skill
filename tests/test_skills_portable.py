import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO_ROOT / "skills"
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
    assert "ANTHROPIC_BASE_URL alone will not work" in text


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
            (REPO_ROOT / "scripts").rglob("*.py")):
        assert '"candidates"' not in read_text(path), path
        assert "gpu.candidates" not in read_text(path), path


def test_deploy_skill_says_reference_gpus_is_not_a_filter():
    text = (SKILLS_DIR / "vastai-deploy" / "SKILL.md").read_text(encoding="utf-8")
    assert "reference_gpus" in text
    assert "not sent to the offer search" in text
