import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def test_agents_md_names_all_three_skills():
    text = read("AGENTS.md")
    for skill in ["llm-sizing", "vastai-deploy", "vastai-manage"]:
        assert skill in text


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


def test_claude_code_adapter_is_valid_json_and_not_load_bearing():
    manifest = json.loads(read("adapters/claude-code/.claude-plugin/plugin.json"))
    assert manifest["name"]
    assert "description" in manifest
    # The adapter must not be the only place skills are declared.
    assert (REPO_ROOT / "skills" / "llm-sizing" / "SKILL.md").is_file()


def test_no_harness_identifier_leaked_into_the_portable_tree():
    """The adapter may name its harness; skills/ and scripts/ may not."""
    for directory in ("skills", "scripts"):
        for path in (REPO_ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md", ".json"):
                assert "CLAUDE_PLUGIN_ROOT" not in path.read_text(encoding="utf-8")
