import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# The portable bundle (skills/, scripts/, AGENTS.md) sits at the repository root,
# alongside README.md and the Claude Code plugin manifest in .claude-plugin/.
BUNDLE_ROOT = REPO_ROOT
EXPECTED_CLI_NAMES = [
    "preflight", "size_model", "find_offers", "verify_endpoint",
    "deploy", "status", "destroy",
]
EXPECTED_SKILL_NAMES = ["llm-sizing", "vastai-deploy", "vastai-manage"]
AGENTS_FORBIDDEN_PHRASES = [
    "CLAUDE_PLUGIN_ROOT", "Bash tool", "Read tool", "Write tool", "Edit tool",
    "claude code", "opencode", "the Task tool",
]


def read(name):
    return (BUNDLE_ROOT / name).read_text(encoding="utf-8")


def test_agents_md_names_all_three_skills():
    text = read("AGENTS.md")
    assert len(EXPECTED_SKILL_NAMES) == 3
    for skill in EXPECTED_SKILL_NAMES:
        assert (BUNDLE_ROOT / "skills" / skill / "SKILL.md").is_file()
        assert "skills/{}/SKILL.md".format(skill) in text


def test_agents_md_has_no_harness_or_tool_identifiers():
    text = read("AGENTS.md")
    for phrase in AGENTS_FORBIDDEN_PHRASES:
        assert phrase.lower() not in text.lower()


def test_agents_md_says_when_each_skill_applies():
    text = read("AGENTS.md").lower()
    assert "use when" in text or "use this when" in text


def test_readme_has_a_row_for_every_named_harness():
    text = read("README.md")
    for harness in ["Claude Code", "Codex", "opencode", "Hermes", "openclaw",
                    "Any other harness"]:
        assert harness in text


def test_readme_documents_a_zip_path_for_users_without_git():
    text = read("README.md").lower()
    assert "zip" in text
    assert "without git" in text or "no git" in text


def test_readme_names_every_shipped_cli():
    assert len(EXPECTED_CLI_NAMES) == 7
    text = read("README.md")
    for name in EXPECTED_CLI_NAMES:
        assert (BUNDLE_ROOT / "scripts" / (name + ".py")).is_file()
        assert "scripts/{}.py".format(name) in text


def test_readme_states_the_only_runtime_requirement():
    text = read("README.md")
    assert "Python 3.9" in text
    assert "no pip install" in text.lower() or "no dependencies" in text.lower()
    assert "vastai CLI" in text or "vast.ai CLI" in text


def test_readme_does_not_require_setting_an_env_var_to_install():
    """VASTAI_LLM_ROOT is an override for unusual installs, never a required step."""
    text = read("README.md")
    assert "VASTAI_LLM_ROOT" in text
    assert "optional" in text.lower()


def test_claude_code_plugin_manifest_is_valid_json_and_not_load_bearing():
    manifest = json.loads(read(".claude-plugin/plugin.json"))
    assert manifest["name"]
    assert "description" in manifest
    # The manifest must not be the only place skills are declared.
    assert (BUNDLE_ROOT / "skills" / "llm-sizing" / "SKILL.md").is_file()


def test_claude_code_plugin_skills_path_resolves_to_real_skill_directory():
    manifest = json.loads(read(".claude-plugin/plugin.json"))
    resolved_skills = (BUNDLE_ROOT / manifest["skills"]).resolve()
    assert resolved_skills == (BUNDLE_ROOT / "skills").resolve()
    assert resolved_skills.is_dir()


def test_claude_code_marketplace_lists_the_plugin_at_the_root():
    marketplace = json.loads(read(".claude-plugin/marketplace.json"))
    plugin = json.loads(read(".claude-plugin/plugin.json"))
    entries = [p for p in marketplace["plugins"] if p["name"] == plugin["name"]]
    assert len(entries) == 1
    assert entries[0]["source"] == "./"


def test_no_harness_identifier_leaked_into_the_portable_tree():
    """The plugin manifest may name its harness; skills/ and scripts/ may not."""
    for directory in ("skills", "scripts"):
        for path in (BUNDLE_ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md", ".json"):
                assert "CLAUDE_PLUGIN_ROOT" not in path.read_text(encoding="utf-8")


def _destroy_instance_commands(text):
    return re.findall(r"destroy\.py --instance[^\n]*", text)


def test_all_destroy_instance_commands_are_actionable():
    deploy_commands = _destroy_instance_commands(read("scripts/deploy.py"))
    assert len(deploy_commands) == 6
    assert all("--yes" in command for command in deploy_commands)

    script_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((BUNDLE_ROOT / "scripts").rglob("*.py"))
    )
    shipped_commands = _destroy_instance_commands(script_text + "\n" + read("README.md"))
    # +1 over the prior count: destroy.py's own no-instance-given error message now names
    # both accepted forms, including the --instance one, per Task 13.
    assert len(shipped_commands) == 9
    assert all("--yes" in command for command in shipped_commands)

    skill_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((BUNDLE_ROOT / "skills").rglob("*.md"))
    )
    skill_commands = _destroy_instance_commands(skill_text)
    assert len(skill_commands) == 4
    assert all("--yes" in command for command in skill_commands)
