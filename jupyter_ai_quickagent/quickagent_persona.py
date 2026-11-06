"""QuickAgent persona for Jupyter AI using LangChain Deep Agents."""

import asyncio
import os
import time
from typing import Any, Optional

from jupyter_ai_persona_manager import BasePersona, PersonaDefaults
from jupyterlab_chat.models import Message, NewMessage as _NewMessage

from .agent_store import (
    COMMON_TOOLS,
    SEARCH_TOOL_API_KEYS,
    SEARCH_TOOLS,
    AgentConfig,
    delete_agent,
    list_agents,
    load_agent,
    save_agent,
)
from .claude_cli import find_claude_cli, has_claude_mention, strip_claude_mention
from .prompt_template import QUICKAGENT_SYSTEM_PROMPT_TEMPLATE

QUICKAGENT_AVATAR_PATH = str(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "static", "quickagent.svg")
    )
)

# Interactive setup states
STATE_IDLE = "idle"
STATE_ASK_NAME = "ask_name"
STATE_ASK_PURPOSE = "ask_purpose"
STATE_ASK_TOOLS = "ask_tools"
STATE_ASK_SEARCH = "ask_search"
STATE_ASK_API_KEY = "ask_api_key"
STATE_ASK_SKILLS = "ask_skills"
STATE_CONFIRM = "confirm"


class QuickAgentPersona(BasePersona):
    """
    A Jupyter AI persona that creates and runs LangChain Deep Agents.

    Supports an interactive setup flow where users configure:
    - Agent name and purpose
    - Common tools (file ops, shell, Python REPL, etc.)
    - Search tools (Tavily, DuckDuckGo, Wikipedia, etc.)

    Saved agents persist to disk and can be invoked by name.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._setup_state: str = STATE_IDLE
        self._pending_config: dict[str, Any] = {}
        self._active_agent_name: Optional[str] = None
        self._conversation_history: list[dict[str, str]] = []

    @property
    def defaults(self):
        return PersonaDefaults(
            name="QuickAgent",
            avatar_path=QUICKAGENT_AVATAR_PATH,
            description=(
                "An interactive quick agent builder powered by LangChain Deep Agents. "
                "Create, configure, save, and run autonomous agents with tools and search."
            ),
            system_prompt="You are QuickAgent, an AI agent builder for JupyterLab.",
        )

    def _strip_mention(self, body: str) -> str:
        """Strip @QuickAgent (or any @mention of this persona) from the message body."""
        import re
        # Remove @-mentions that match this persona's name (case-insensitive)
        cleaned = re.sub(r"@\S+\s*", "", body, count=1).strip()
        return cleaned

    async def process_message(self, message: Message) -> None:
        body = self._strip_mention(message.body.strip())

        # If in interactive setup flow, continue it (takes priority over commands)
        if self._setup_state != STATE_IDLE:
            await self._handle_setup_step(body)
            return

        # !Claude token → delegate to the Claude Code CLI instead of LiteLLM
        if has_claude_mention(body):
            claude_prompt = strip_claude_mention(body)
            await self._run_claude_cli(claude_prompt, message)
            return

        # Handle commands (e.g. "create", "list", "use MyAgent")
        first_word = body.split()[0].lower() if body else ""
        if first_word in ("create", "list", "use", "delete", "info", "run", "help"):
            await self._handle_command(body)
            return

        # If there's an active agent, run the message through it
        if self._active_agent_name:
            await self._run_agent(self._active_agent_name, body, message)
            return

        # Default: show help
        await self._show_help()

    async def _handle_command(self, body: str) -> None:
        # body is already stripped of @mention, e.g. "create", "use My Agent", "list"
        parts = body.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "create":
            await self._start_setup()
        elif cmd == "list":
            await self._list_agents()
        elif cmd == "run" and arg:
            await self._run_agent(arg, None, None)
        elif cmd == "use" and arg:
            config = load_agent(arg)
            if config:
                self._active_agent_name = arg
                self._conversation_history = []
                self.send_message(
                    f"**Switched to agent: {config.name}**\n\n"
                    f"*{config.purpose}*\n\n"
                    "Send me a message and I'll process it with this agent. "
                    "Say `create` to make a new agent or `list` to see all agents."
                )
            else:
                self.send_message(
                    f"Agent **{arg}** not found. Say `list` to see saved agents."
                )
        elif cmd == "delete" and arg:
            if delete_agent(arg):
                if self._active_agent_name == arg:
                    self._active_agent_name = None
                self.send_message(f"Deleted agent **{arg}**.")
            else:
                self.send_message(f"Agent **{arg}** not found.")
        elif cmd == "info" and arg:
            await self._show_agent_info(arg)
        else:
            await self._show_help()

    async def _show_help(self) -> None:
        agents = list_agents()
        agent_list = ""
        if agents:
            agent_list = "\n\n**Saved agents:**\n"
            for a in agents:
                agent_list += f"- `{a.name}` — {a.purpose}\n"

        claude_status = (
            f"`claude` found at `{find_claude_cli()}`"
            if find_claude_cli()
            else "`claude` **not found** — install with `npm install -g @anthropic-ai/claude-code`"
        )

        self.send_message(
            "**QuickAgent** — Build and run autonomous agents in JupyterLab\n\n"
            "**Commands** (send as a message to @QuickAgent):\n"
            "- `create` — Interactively create a new agent\n"
            "- `list` — List all saved agents\n"
            "- `use <name>` — Activate a saved agent for conversation\n"
            "- `run <name>` — Run a saved agent\n"
            "- `info <name>` — Show agent configuration details\n"
            "- `delete <name>` — Delete a saved agent\n"
            "- `help` — Show this help message\n\n"
            "**Claude Code CLI** (add `!Claude` anywhere in your message):\n"
            "- Routes the prompt directly to the local `claude` CLI instead of\n"
            "  the LiteLLM model configured in AI Settings.\n"
            f"- Status: {claude_status}\n"
            "- Example: `@QuickAgent !Claude refactor this function`\n"
            f"{agent_list}\n"
            "To get started, send `@QuickAgent create` to build your first agent!"
        )

    async def _list_agents(self) -> None:
        agents = list_agents()
        if not agents:
            self.send_message(
                "No saved agents yet. Say `create` to build one!"
            )
            return

        lines = ["**Saved Quick Agents:**\n"]
        for a in agents:
            tools = ", ".join(a.tools) if a.tools else "none"
            search = ", ".join(a.search_tools) if a.search_tools else "none"
            skills = a.skills_dir if a.skills_dir else "none"
            active = " *(active)*" if a.name == self._active_agent_name else ""
            lines.append(
                f"### {a.name}{active}\n"
                f"- **Purpose:** {a.purpose}\n"
                f"- **Tools:** {tools}\n"
                f"- **Search:** {search}\n"
                f"- **Skills dir:** {skills}\n"
            )
        self.send_message("\n".join(lines))

    async def _show_agent_info(self, name: str) -> None:
        config = load_agent(name)
        if not config:
            self.send_message(f"Agent **{name}** not found.")
            return

        tools_desc = "\n".join(
            f"  - `{t}`: {COMMON_TOOLS.get(t, SEARCH_TOOLS.get(t, 'custom'))}"
            for t in config.tools
        )
        search_desc = "\n".join(
            f"  - `{t}`: {SEARCH_TOOLS.get(t, 'custom')}"
            for t in config.search_tools
        )
        skills_display = config.skills_dir if config.skills_dir else "none"

        # Show the model from jupyternaut AI settings
        cm = self._get_config_manager()
        model_display = cm.chat_model if cm and cm.chat_model else "(not configured)"

        self.send_message(
            f"## Agent: {config.name}\n\n"
            f"**Purpose:** {config.purpose}\n\n"
            f"**Model (from AI Settings):** `{model_display}`\n\n"
            f"**Tools:**\n{tools_desc or '  none'}\n\n"
            f"**Search tools:**\n{search_desc or '  none'}\n\n"
            f"**Skills directory:** `{skills_display}`\n\n"
            f"Say `use {config.name}` to activate this agent."
        )

    # ---- Interactive setup flow ----

    async def _start_setup(self) -> None:
        self._setup_state = STATE_ASK_NAME
        self._pending_config = {}
        self.send_message(
            "**Let's create a new Quick Agent!**\n\n"
            "**Step 1/5:** What would you like to name your agent?\n\n"
            "*(e.g., `Research Assistant`, `Code Reviewer`, `Data Analyst`)*"
        )

    async def _handle_setup_step(self, body: str) -> None:
        if self._setup_state == STATE_ASK_NAME:
            self._pending_config["name"] = body
            self._setup_state = STATE_ASK_PURPOSE
            self.send_message(
                f"Great! Your agent will be called **{body}**.\n\n"
                "**Step 2/5:** What should this agent do? Describe its purpose.\n\n"
                "*(e.g., `Research topics on the web and write comprehensive summaries`, "
                "`Review Python code for bugs and suggest improvements`, "
                "`Analyze CSV data files and create visualizations`)*"
            )

        elif self._setup_state == STATE_ASK_PURPOSE:
            self._pending_config["purpose"] = body
            self._setup_state = STATE_ASK_TOOLS

            tools_list = "\n".join(
                f"  {i+1}. `{name}` — {desc}"
                for i, (name, desc) in enumerate(COMMON_TOOLS.items())
            )
            self.send_message(
                "**Step 3/5:** Which tools should your agent have?\n\n"
                f"**Available tools:**\n{tools_list}\n\n"
                "Enter the tool names separated by commas, or type:\n"
                "- `all` for all tools\n"
                "- `none` to skip\n"
                "- `default` for `execute, read_file, write_file, edit_file, ls, grep`\n\n"
                "*(e.g., `execute, read_file, write_file, python_repl`)*"
            )

        elif self._setup_state == STATE_ASK_TOOLS:
            tools = self._parse_tool_selection(body, COMMON_TOOLS)
            self._pending_config["tools"] = tools
            self._setup_state = STATE_ASK_SEARCH

            search_list = "\n".join(
                f"  {i+1}. `{name}` — {desc}"
                for i, (name, desc) in enumerate(SEARCH_TOOLS.items())
            )
            self.send_message(
                "**Step 4/5:** Which search tools should your agent use?\n\n"
                f"**Available search tools:**\n{search_list}\n\n"
                "Enter the tool names separated by commas, or type:\n"
                "- `all` for all search tools\n"
                "- `none` to skip\n\n"
                "*(Note: Some search tools require API keys set as environment variables)*"
            )

        elif self._setup_state == STATE_ASK_SEARCH:
            search_tools = self._parse_tool_selection(body, SEARCH_TOOLS)
            self._pending_config["search_tools"] = search_tools

            # Check for missing API keys
            missing_keys = self._get_missing_api_keys(search_tools)
            if missing_keys:
                self._pending_config["_missing_keys"] = list(missing_keys.items())
                self._setup_state = STATE_ASK_API_KEY
                env_var, tool_name = self._pending_config["_missing_keys"][0]
                self.send_message(
                    f"**API key required:** The `{tool_name}` tool needs "
                    f"the `{env_var}` environment variable.\n\n"
                    f"Please enter your `{env_var}` value, or type `skip` to "
                    f"remove this tool from the agent."
                )
            else:
                self._setup_state = STATE_ASK_SKILLS
                self._prompt_skills_dir()

        elif self._setup_state == STATE_ASK_API_KEY:
            missing_keys = self._pending_config.get("_missing_keys", [])
            if not missing_keys:
                self._setup_state = STATE_ASK_SKILLS
                self._prompt_skills_dir()
                return

            env_var, tool_name = missing_keys[0]
            if body.strip().lower() == "skip":
                # Remove this tool from the selection
                self._pending_config["search_tools"] = [
                    t for t in self._pending_config["search_tools"] if t != tool_name
                ]
                self.send_message(f"Removed `{tool_name}` from agent tools.")
            else:
                os.environ[env_var] = body.strip()
                self.send_message(f"`{env_var}` set for this session.")

            missing_keys.pop(0)
            if missing_keys:
                self._pending_config["_missing_keys"] = missing_keys
                env_var, tool_name = missing_keys[0]
                self.send_message(
                    f"**API key required:** The `{tool_name}` tool needs "
                    f"the `{env_var}` environment variable.\n\n"
                    f"Please enter your `{env_var}` value, or type `skip` to "
                    f"remove this tool from the agent."
                )
            else:
                self._pending_config.pop("_missing_keys", None)
                self._setup_state = STATE_ASK_SKILLS
                self._prompt_skills_dir()

        elif self._setup_state == STATE_ASK_SKILLS:
            skills_dir = self._parse_skills_dir(body)
            self._pending_config["skills_dir"] = skills_dir
            self._setup_state = STATE_CONFIRM

            config_data = {k: v for k, v in self._pending_config.items() if not k.startswith("_")}
            config = AgentConfig(**config_data)
            tools_str = ", ".join(config.tools) if config.tools else "none"
            search_str = ", ".join(config.search_tools) if config.search_tools else "none"
            skills_str = config.skills_dir if config.skills_dir else "none"

            self.send_message(
                "**Review your agent configuration:**\n\n"
                f"- **Name:** {config.name}\n"
                f"- **Purpose:** {config.purpose}\n"
                f"- **Tools:** {tools_str}\n"
                f"- **Search tools:** {search_str}\n"
                f"- **Skills directory:** {skills_str}\n\n"
                "Type `yes` to save, or `no` to cancel."
            )

        elif self._setup_state == STATE_CONFIRM:
            if body.lower() in ("yes", "y", "save", "ok"):
                config_data = {k: v for k, v in self._pending_config.items() if not k.startswith("_")}
                config = AgentConfig(**config_data)
                path = save_agent(config)
                self._active_agent_name = config.name
                self._setup_state = STATE_IDLE
                self._pending_config = {}
                self.send_message(
                    f"**Agent `{config.name}` saved and activated!**\n\n"
                    f"Saved to: `{path}`\n\n"
                    f"You can now send messages and I'll process them with this agent.\n\n"
                    f"You can also invoke it later with `@QuickAgent use {config.name}`."
                )
            else:
                self._setup_state = STATE_IDLE
                self._pending_config = {}
                self.send_message("Agent creation cancelled.")

    def _parse_tool_selection(
        self, body: str, available: dict[str, str]
    ) -> list[str]:
        lower = body.strip().lower()
        if lower == "none":
            return []
        if lower == "all":
            return list(available.keys())
        if lower == "default" and available is COMMON_TOOLS:
            return ["execute", "read_file", "write_file", "edit_file", "ls", "grep"]

        selected = []
        for part in body.split(","):
            name = part.strip().lower()
            if name in available:
                selected.append(name)
        return selected

    def _get_missing_api_keys(self, search_tools: list[str]) -> dict[str, str]:
        """Return {env_var: tool_name} for tools that need an API key not currently set."""
        missing = {}
        for tool_name in search_tools:
            env_var = SEARCH_TOOL_API_KEYS.get(tool_name)
            if env_var and not os.environ.get(env_var):
                missing[env_var] = tool_name
        return missing

    def _prompt_skills_dir(self) -> None:
        """Send the skills directory prompt message."""
        self.send_message(
            "**Step 5/5:** Do you have a **skills directory** for this agent?\n\n"
            "A skills directory contains `.md` files with specialized instructions, "
            "domain knowledge, or workflows that the agent should follow. "
            "All `.md` files in the directory will be loaded into the agent's context.\n\n"
            "Enter the directory path, or type `none` to skip.\n\n"
            "*(Use `~` for your home directory, e.g. `~/skills` or `~/projects/my-skills`)*\n\n"
            "**Note:** Avoid starting with `/` — use `~` or a relative path instead."
        )

    def _parse_skills_dir(self, body: str) -> str:
        """Parse a skills directory path from user input."""
        lower = body.strip().lower()
        if lower in ("none", "skip", ""):
            return ""

        path = body.strip()
        expanded = os.path.expanduser(path)
        return os.path.abspath(expanded)

    def _find_project_root(self, skills_dir: str) -> str:
        """Walk up from the skills directory to find the project root.

        Looks for a directory containing .claude, .git, or pyproject.toml.
        Falls back to the parent of .claude if found in the path.
        """
        path = os.path.abspath(skills_dir)
        # If .claude is in the path, the project root is its parent
        parts = path.split(os.sep)
        if ".claude" in parts:
            idx = parts.index(".claude")
            return os.sep.join(parts[:idx])
        # Otherwise walk up looking for project markers
        current = path
        for _ in range(10):
            parent = os.path.dirname(current)
            if parent == current:
                break
            if any(
                os.path.exists(os.path.join(parent, marker))
                for marker in (".git", ".claude", "pyproject.toml", "package.json")
            ):
                return parent
            current = parent
        return os.path.dirname(skills_dir)

    def _load_skill_content(self, skills_dir: str) -> tuple[str, list[str]]:
        """Load all .md files from the skills directory, recursively.

        Returns a tuple of (concatenated content, list of relative paths loaded).
        """
        if not skills_dir or not os.path.isdir(skills_dir):
            return "", []

        sections = []
        loaded_paths = []
        for dirpath, _, filenames in os.walk(skills_dir):
            for filename in sorted(filenames):
                if filename.endswith(".md"):
                    filepath = os.path.join(dirpath, filename)
                    rel_path = os.path.relpath(filepath, skills_dir)
                    try:
                        with open(filepath) as f:
                            content = f.read()
                        sections.append(
                            f"--- Skill: {rel_path} ---\n{content}"
                        )
                        loaded_paths.append(rel_path)
                    except OSError:
                        pass
        return "\n\n".join(sections), loaded_paths

    # ---- Claude Code CLI delegation ----

    def _get_jupyter_root_dir(self) -> str:
        """Return the JupyterLab server root directory.

        This is passed as the working directory to the ``claude`` subprocess so
        that Claude Code picks up the correct project config (``~/.claude`` or a
        ``CLAUDE.md`` in the project root).  Falls back to the user's home
        directory if the root cannot be determined.
        """
        try:
            root_dir = self.parent.parent.serverapp.root_dir
            if root_dir:
                return str(root_dir)
        except AttributeError:
            pass
        return os.path.expanduser("~")

    async def _run_claude_cli(self, prompt: str, message: Optional[Message]) -> None:
        """Delegate *prompt* to the Claude Code CLI and stream the response.

        Called when the user's message contains a ``!Claude`` token.  The
        ``claude -p <prompt>`` subprocess is run with the JupyterLab root as the
        working directory, and its stdout is streamed back through the chat.
        """
        from .claude_cli import stream_claude_response

        if not prompt:
            self.send_message(
                "Please include a prompt after `!Claude`, for example:\n\n"
                "`@QuickAgent !Claude what does this function do?`"
            )
            return

        # Early check so we can give a friendly error without creating a timer.
        if not find_claude_cli():
            self.send_message(
                "**Claude Code CLI not found on PATH.**\n\n"
                "Install it with:\n"
                "```bash\n"
                "npm install -g @anthropic-ai/claude-code\n"
                "```\n"
                "See https://claude.ai/code for the full setup guide."
            )
            return

        start_time = time.monotonic()

        timer_id = self.chat.add_message(
            _NewMessage(body="*⚡ Claude CLI — Elapsed: 0s*", sender=self.id),
            trigger_actions=[],
        )

        async def _tick_timer():
            try:
                while True:
                    await asyncio.sleep(1)
                    elapsed = int(time.monotonic() - start_time)
                    self.chat.update_message(
                        Message(
                            id=timer_id,
                            body=f"*⚡ Claude CLI — Elapsed: {elapsed}s*",
                            time=time.time(),
                            sender=self.id,
                            raw_time=False,
                        )
                    )
            except asyncio.CancelledError:
                pass

        timer_task = asyncio.create_task(_tick_timer())

        try:
            cwd = self._get_jupyter_root_dir()
            full_prompt, skill_paths = self._build_claude_cli_prompt(prompt, message)

            # Report which skill files were loaded into the context.
            if skill_paths:
                skills_list = "\n".join(f"- `{p}`" for p in skill_paths)
                self.send_message(f"**Using skills:**\n{skills_list}")

            response_gen = stream_claude_response(full_prompt, cwd=cwd)
            await self.stream_message(response_gen)
        except RuntimeError as e:
            self.send_message(str(e))
        except Exception as e:
            self.log.exception("Error running Claude Code CLI.")
            self.send_message(f"**Error running Claude Code CLI:** {e}")
        finally:
            timer_task.cancel()
            elapsed = time.monotonic() - start_time
            self.chat.update_message(
                Message(
                    id=timer_id,
                    body=f"*⚡ Claude CLI — Completed in {elapsed:.1f}s*",
                    time=time.time(),
                    sender=self.id,
                    raw_time=False,
                )
            )

    def _build_claude_cli_prompt(
        self, user_message: str, message: Optional[Message]
    ) -> tuple[str, list[str]]:
        """Build the full prompt string sent to the Claude CLI.

        Returns a ``(prompt, skill_paths)`` tuple where *skill_paths* is the
        list of absolute paths of every ``.md`` skill file that was loaded
        (empty when no skills directory is configured or no agent is active).

        When an agent is active its entire configuration is embedded as a
        preamble so Claude Code has the same context that the LangChain deep
        agent would have:

        * **System prompt** — rendered from ``QUICKAGENT_SYSTEM_PROMPT_TEMPLATE``
          with the agent's name, purpose, and skills directory content.
        * **Configured tools** — the list of common tools selected for this agent.
        * **Configured search tools** — the list of search tools selected for
          this agent.
        * **Custom system prompt override** — if the agent has an explicit
          ``system_prompt`` field, it is appended as additional instructions.
        * **Attachment / sender context** — notebook selections or file
          attachments included with the message.
        * **User request** — the actual text the user typed after ``!Claude``.

        If no agent is active only the attachment context and user message are
        forwarded.
        """
        # ---- attachment / sender context (mirrors _run_agent) ----
        attachment_ctx = (self.process_attachments(message) or "") if message else ""
        if message and attachment_ctx:
            attachment_ctx = f"User's username is '{message.sender}'\n\n{attachment_ctx}"
        elif message:
            attachment_ctx = f"User's username is '{message.sender}'"

        # ---- no active agent: simple pass-through ----
        if not self._active_agent_name:
            parts = [p for p in (attachment_ctx, user_message) if p]
            return "\n\n".join(parts), []

        config = load_agent(self._active_agent_name)
        if not config:
            parts = [p for p in (attachment_ctx, user_message) if p]
            return "\n\n".join(parts), []

        # ---- load skills, collecting absolute paths for display ----
        skill_content: str = ""
        skill_rel_paths: list[str] = []
        if config.skills_dir:
            skill_content, skill_rel_paths = self._load_skill_content(config.skills_dir)

        # Absolute paths shown to the user
        skill_abs_paths: list[str] = [
            os.path.join(config.skills_dir, rel) for rel in skill_rel_paths
        ]

        skills_dir = config.skills_dir
        skills_dir_parent = self._find_project_root(skills_dir) if skills_dir else ""

        # ---- render system prompt (name, purpose, skills, context) ----
        system_prompt = QUICKAGENT_SYSTEM_PROMPT_TEMPLATE.render(
            persona_name=config.name,
            purpose=config.purpose,
            context=attachment_ctx,
            skills=skill_content,
            skills_dir=skills_dir,
            skills_dir_parent=skills_dir_parent,
            home_dir=os.path.expanduser("~"),
        )

        sections: list[str] = [system_prompt]

        # ---- configured tools ----
        if config.tools:
            tool_lines = "\n".join(
                f"  - {t}: {COMMON_TOOLS.get(t, 'custom tool')}"
                for t in config.tools
            )
            sections.append(
                "Configured tools (use these capabilities when applicable):\n"
                + tool_lines
            )

        # ---- configured search tools ----
        if config.search_tools:
            search_lines = "\n".join(
                f"  - {t}: {SEARCH_TOOLS.get(t, 'custom search tool')}"
                for t in config.search_tools
            )
            sections.append("Configured search tools:\n" + search_lines)

        # ---- custom system prompt override ----
        if config.system_prompt:
            sections.append("Additional instructions:\n" + config.system_prompt)

        # ---- user request ----
        sections.append("---\n\nUser request:\n" + user_message)

        return "\n\n".join(sections), skill_abs_paths

    # ---- LLM from jupyternaut config ----

    def _get_config_manager(self):
        """
        Get the ConfigManager from jupyternaut's server extension settings.
        This reuses whatever LLM the user has already authenticated in
        Jupyter AI's 'Settings > AI Settings'.

        Chain: persona.parent -> PersonaManager
               PersonaManager.parent -> PersonaManagerExtension
               extension.serverapp.web_app.settings -> global settings dict
        """
        try:
            # self.parent = PersonaManager, self.parent.parent = PersonaManagerExtension
            settings = self.parent.parent.serverapp.web_app.settings
            cm = settings.get("jupyternaut.config_manager")
            if cm is not None:
                return cm
        except AttributeError:
            pass
        return None

    def _get_chat_model(self):
        """
        Build a ChatLiteLLM instance using the model and credentials
        configured in Jupyter AI settings (same model as Jupyternaut).
        """
        from jupyter_ai_jupyternaut.jupyternaut.chat_models import ChatLiteLLM

        cm = self._get_config_manager()
        if cm is None:
            raise RuntimeError(
                "Jupyternaut config manager not found. "
                "Make sure jupyter_ai_jupyternaut is installed and a chat model "
                "is configured in Settings > AI Settings."
            )

        model_id = cm.chat_model
        if not model_id:
            raise RuntimeError(
                "No chat model is configured. "
                "Please set one in Settings > AI Settings first."
            )

        model_args = dict(cm.chat_model_args)
        # litellm's completion() unconditionally imports its MCP gateway handler
        # whenever tools are bound, which fails on mcp<2.2 (installed here is 1.x)
        # with "cannot import name 'CacheableResult' from 'mcp.types'". Skip that
        # handler since QuickAgent doesn't use litellm's MCP gateway.
        model_args["model_kwargs"] = {
            **model_args.get("model_kwargs", {}),
            "_skip_mcp_handler": True,
        }
        return ChatLiteLLM(**model_args, model=model_id, streaming=True)

    # ---- Agent execution ----

    async def _run_agent(
        self,
        agent_name: str,
        user_message: Optional[str],
        message: Optional[Message],
    ) -> None:
        config = load_agent(agent_name)
        if not config:
            self.send_message(
                f"Agent **{agent_name}** not found. "
                "Say `list` to see saved agents."
            )
            return

        if not user_message:
            self.send_message(
                f"**Agent `{config.name}` is ready.**\n\n"
                f"*{config.purpose}*\n\n"
                "Send a message and I'll process it with this agent."
            )
            self._active_agent_name = config.name
            return

        start_time = time.monotonic()

        # Create a timer message that ticks every second while the agent runs
        timer_id = self.chat.add_message(
            _NewMessage(body="*Elapsed: 0s*", sender=self.id),
            trigger_actions=[],
        )

        async def _tick_timer():
            try:
                while True:
                    await asyncio.sleep(1)
                    elapsed = int(time.monotonic() - start_time)
                    self.chat.update_message(
                        Message(
                            id=timer_id,
                            body=f"*Elapsed: {elapsed}s*",
                            time=time.time(),
                            sender=self.id,
                            raw_time=False,
                        )
                    )
            except asyncio.CancelledError:
                pass

        timer_task = asyncio.create_task(_tick_timer())

        try:
            model = self._get_chat_model()

            context = ""
            if message:
                context = self.process_attachments(message) or ""
                context = f"User's username is '{message.sender}'\n\n" + context

            skill_content = ""
            skill_names: list[str] = []
            if config.skills_dir:
                skill_content, skill_names = self._load_skill_content(config.skills_dir)

            display_skills = [
                s for s in skill_names
                if "skills" in os.path.join(config.skills_dir, s).split(os.sep)
            ]
            if display_skills:
                skills_list = ", ".join(
                    f"`{os.path.join(config.skills_dir, s)}`" for s in display_skills
                )
                self.send_message(f"**Using skills:** {skills_list}")

            skills_dir = config.skills_dir
            skills_dir_parent = self._find_project_root(skills_dir) if skills_dir else ""

            system_prompt = QUICKAGENT_SYSTEM_PROMPT_TEMPLATE.render(
                persona_name=config.name,
                purpose=config.purpose,
                context=context,
                skills=skill_content,
                skills_dir=skills_dir,
                skills_dir_parent=skills_dir_parent,
                home_dir=os.path.expanduser("~"),
            )

            agent = self._build_agent(config, model, system_prompt)

            # Build messages from conversation history + current query
            messages = list(self._conversation_history)
            messages.append({"role": "user", "content": user_message})

            # Run the deep agent and stream the response, capturing the full reply
            response_chunks: list[str] = []

            async def create_aiter():
                async for token, metadata in agent.astream(
                    {"messages": messages},
                    stream_mode="messages",
                ):
                    node = metadata.get("langgraph_node", "")
                    if node == "model" and hasattr(token, "text") and token.text:
                        response_chunks.append(token.text)
                        yield token.text

            response_aiter = create_aiter()
            await self.stream_message(response_aiter)

            # Store the exchange in conversation history
            self._conversation_history.append({"role": "user", "content": user_message})
            self._conversation_history.append({"role": "assistant", "content": "".join(response_chunks)})

        except RuntimeError as e:
            self.send_message(str(e))
        except ImportError as e:
            self.send_message(
                f"**Missing dependency:** {e}\n\n"
                "Please install the required packages:\n"
                "```bash\n"
                "pip install deepagents jupyter_ai_quickagent\n"
                "```"
            )
        except Exception as e:
            self.log.exception("Error running deep agent.")
            self.send_message(f"**Error running agent:** {e}")
        finally:
            timer_task.cancel()
            elapsed = time.monotonic() - start_time
            self.chat.update_message(
                Message(
                    id=timer_id,
                    body=f"*Completed in {elapsed:.1f}s*",
                    time=time.time(),
                    sender=self.id,
                    raw_time=False,
                )
            )

    def _build_agent(self, config: AgentConfig, model, system_prompt: str):
        """Build a deep agent from a saved configuration, using the provided LLM."""
        from pathlib import Path

        from deepagents import create_deep_agent
        from deepagents.backends import LocalShellBackend

        tools = self._resolve_tools(config)

        backend = LocalShellBackend(
            root_dir=Path.home(),
            virtual_mode=False,
        )

        agent = create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            backend=backend,
        )
        return agent

    def _resolve_tools(self, config: AgentConfig) -> list:
        """Resolve tool names to actual LangChain tool objects."""
        tools = []

        # Common tools (most are built-in to deepagents; we only add custom ones)
        for tool_name in config.tools:
            tool = self._get_common_tool(tool_name)
            if tool:
                tools.append(tool)

        # Search tools
        for tool_name in config.search_tools:
            tool = self._get_search_tool(tool_name)
            if tool:
                tools.append(tool)

        return tools

    def _get_common_tool(self, name: str):
        """Get a common tool by name. Returns None for tools provided by deepagents natively."""
        try:
            if name == "web_fetch":
                return self._make_web_fetch_tool()
        except Exception as e:
            self.log.warning(f"Common tool '{name}' failed to initialize: {e}")
        return None

    def _make_web_fetch_tool(self):
        """Create a web_fetch tool that fetches content from a URL."""
        from langchain_core.tools import tool

        @tool
        def web_fetch(url: str) -> str:
            """Fetch and return the text content of a web page at the given URL."""
            import httpx
            from html.parser import HTMLParser

            class _TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self._pieces: list[str] = []
                    self._skip = False

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style", "noscript"):
                        self._skip = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style", "noscript"):
                        self._skip = False

                def handle_data(self, data):
                    if not self._skip:
                        text = data.strip()
                        if text:
                            self._pieces.append(text)

                def get_text(self) -> str:
                    return "\n".join(self._pieces)

            try:
                resp = httpx.get(url, follow_redirects=True, timeout=30)
                resp.raise_for_status()
            except httpx.HTTPError as e:
                return f"Error fetching URL: {e}"

            content_type = resp.headers.get("content-type", "")
            if "html" in content_type:
                extractor = _TextExtractor()
                extractor.feed(resp.text)
                return extractor.get_text()[:50000]
            else:
                return resp.text[:50000]

        return web_fetch

    def _get_search_tool(self, name: str):
        """Get a search tool by name, returning None if unavailable."""
        try:
            if name == "tavily_search":
                from langchain_tavily import TavilySearch
                return TavilySearch(max_results=5)
            elif name == "duckduckgo_search":
                from langchain_community.tools import DuckDuckGoSearchResults
                return DuckDuckGoSearchResults()
            elif name == "wikipedia":
                from langchain_community.tools import WikipediaQueryRun
                from langchain_community.utilities import WikipediaAPIWrapper
                return WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
            elif name == "arxiv":
                from langchain_community.tools import ArxivQueryRun
                from langchain_community.utilities import ArxivAPIWrapper
                return ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
            elif name == "pubmed":
                from langchain_community.tools import PubmedQueryRun
                from langchain_community.utilities import PubMedAPIWrapper
                return PubmedQueryRun(api_wrapper=PubMedAPIWrapper())
        except ImportError as e:
            self.log.warning(f"Search tool '{name}' not available (missing dependency): {e}")
        except Exception as e:
            self.log.warning(f"Search tool '{name}' failed to initialize: {e}")
        return None
