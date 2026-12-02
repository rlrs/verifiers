"""Pi harness using the upstream pi-acp adapter."""

import json
import logging
import shlex
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harnesses.compaction_trigger import EarlyCompaction
from verifiers.v1.harnesses.node import NODE_BIN_DIR, ensure_node
from verifiers.v1.harnesses.search_tools import check_offline_search_tools
from verifiers.v1.harnesses.utils.install import ensure_installed
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

logger = logging.getLogger(__name__)

KEY_VAR = "PI_INTERCEPT_KEY"

PI_DIR = "/var/tmp/vf-pi"
PACKAGES_DIR = f"{PI_DIR}/mcp"
PI_BIN = f"{PACKAGES_DIR}/node_modules/.bin/pi"
SKILLS_DIR = ".agents/skills"
MCP_VERSION = "2.25.0"
ACP_VERSION = "0.0.33"
MCP_ADAPTER = f"{PACKAGES_DIR}/node_modules/pi-mcp-adapter/index.ts"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/pi-acp"
ACP_COMMAND = [f"{NODE_BIN_DIR}/node", ACP_BIN]
CONTEXT_WINDOW = 131072
RESERVE_TOKENS = 32768
KEEP_RECENT_TOKENS = 16384

# Pi also compacts when the context is over its threshold after the agent run ends. A
# one-prompt session never sends another request, so that summary is wasted compute and
# an untargeted training turn. Compaction during the run and overflow recovery still run.
FINAL_COMPACTION_GUARD = """\
let running = false;
export default function (pi) {
  pi.on("agent_start", async () => { running = true; });
  pi.on("agent_end", async () => { running = false; });
  pi.on("session_before_compact", async (event) => {
    if (!running && !event.willRetry && event.reason !== "manual") return { cancel: true };
  });
}
"""

INSTALL = r"""
set -e
packages=/var/tmp/vf-pi/mcp
export PATH="/var/tmp/vf-node/bin:$PATH"

versions="$VF_PI_VERSION:$VF_PI_MCP_VERSION:$VF_PI_ACP_VERSION"
if [ "$(cat "$packages/.versions" 2>/dev/null)" != "$versions" ]; then
    npm install --prefix "$packages" --ignore-scripts --no-audit --no-fund --omit=dev \
        "@earendil-works/pi-coding-agent@$VF_PI_VERSION" \
        "pi-mcp-adapter@$VF_PI_MCP_VERSION" \
        "pi-acp@$VF_PI_ACP_VERSION" >/dev/null
    printf %s "$versions" > "$packages/.versions"
fi
"""


class PiHarnessConfig(HarnessConfig):
    compaction: bool = False
    """Enable native context compaction, reserving 32K tokens for generation."""
    early_compaction: EarlyCompaction = EarlyCompaction()
    """Compact a share of tasks earlier, at a per-task context size. Pi compacts during a
    run from 0.84.4; older releases compact only after the run ends."""
    skip_final_compaction: bool = False
    """Cancel compaction that starts after the agent run ends. Use it for one-prompt tasks."""

    version: PinnedVersion = "0.84.1"
    """Pi release to install, pinned for reproducibility."""
    transport: Literal["chat_completions", "responses", "anthropic_messages"] = (
        "chat_completions"
    )
    """Model API transport."""


class PiHarness(ACPHarness[PiHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    # Pi's project skill discovery is trust-gated (a prompt print mode can't answer),
    # so the installed skills are passed explicitly via `--skill` at launch.
    SUPPORTS_SKILLS = True

    async def setup(self, runtime: Runtime) -> None:
        await self.install_skills(runtime, SKILLS_DIR)
        await ensure_node(runtime)
        await check_offline_search_tools(runtime)
        logger.info(
            "pi: ensuring Pi %s and pi-acp %s are installed",
            self.config.version,
            ACP_VERSION,
        )
        await ensure_installed(
            runtime,
            directory=PI_DIR,
            install=INSTALL,
            env={
                "VF_PI_VERSION": self.config.version,
                "VF_PI_MCP_VERSION": MCP_VERSION,
                "VF_PI_ACP_VERSION": ACP_VERSION,
            },
            label="pi",
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(data)
        agent_dir = f".vf-pi-agent-{trace.id}"
        reasoning = ctx.sampling.reasoning_effort not in (
            None,
            "none",
        ) or ctx.model.rsplit("/", 1)[-1].startswith(("gpt-5", "o1", "o3", "o4"))
        provider, separator, model = ctx.model.partition("/")
        if not separator:
            provider, model = "openai", ctx.model
        api = {
            "chat_completions": "openai-completions",
            "responses": "openai-responses",
            "anthropic_messages": "anthropic-messages",
        }[self.config.transport]
        base_url = (
            endpoint.removesuffix("/v1")
            if self.config.transport == "anthropic_messages"
            else endpoint
        )
        model_config = {
            "id": model,
            "contextWindow": CONTEXT_WINDOW,
            "maxTokens": ctx.sampling.max_tokens or 16384,
            "reasoning": reasoning,
            "input": ["text", "image"],
            **(
                {"compat": {"sessionAffinityFormat": "openai-nosession"}}
                if self.config.transport == "responses"
                else {}
            ),
        }
        models = {
            "providers": {
                provider: {
                    "baseUrl": base_url,
                    "api": api,
                    "apiKey": f"${KEY_VAR}",
                    "models": [model_config],
                }
            }
        }
        reserve, keep_recent = RESERVE_TOKENS, KEEP_RECENT_TOKENS
        early = self.config.early_compaction.threshold(trace.task.key or trace.task.hash)
        if self.config.compaction and early is not None:
            trace.info["early_compaction_at_tokens"] = early
            reserve = CONTEXT_WINDOW - early
            # Keep a quarter of the trigger so the compacted context has room to grow.
            keep_recent = min(KEEP_RECENT_TOKENS, early // 4)
        await runtime.write(
            f"{agent_dir}/settings.json",
            json.dumps(
                {
                    "compaction": {
                        "enabled": self.config.compaction,
                        "reserveTokens": reserve,
                        "keepRecentTokens": keep_recent,
                    },
                }
            ).encode(),
        )
        await runtime.write(f"{agent_dir}/models.json", json.dumps(models).encode())

        extension_args: list[str] = []
        if self.config.compaction and self.config.skip_final_compaction:
            guard_path = f"{agent_dir}/final-compaction-guard.js"
            await runtime.write(guard_path, FINAL_COMPACTION_GUARD.encode())
            extension_args = ["--extension", guard_path]

        mcp_args: list[str] = []
        if mcp_urls:
            extension_path = f"{agent_dir}/mcp.js"
            mcp = {
                "mcpServers": {
                    name: {"url": url, "lifecycle": "eager"}
                    for name, url in mcp_urls.items()
                }
            }
            extension = (
                f'import {{ createMcpAdapter }} from "{MCP_ADAPTER}";\n'
                "export default createMcpAdapter({ config: "
                f"JSON.parse({json.dumps(json.dumps(mcp))}) }});\n"
            )
            await runtime.write(extension_path, extension.encode())
            mcp_args = ["--extension", extension_path]

        env = {
            **self.config.resolved_env,
            KEY_VAR: secret,
            "PI_CODING_AGENT_DIR": agent_dir,
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
        }
        skill_args = [
            arg
            for skill in self.config.skills
            # Resolve like `install_skills` so the path matches what it wrote.
            for arg in ("--skill", f"{SKILLS_DIR}/{skill.resolve().name}")
        ]
        pi_args = [
            PI_BIN,
            "--no-approve",
            "--provider",
            provider,
            "--model",
            model,
            *extension_args,
            *mcp_args,
            *skill_args,
        ]
        if self.config.disabled_tools:
            pi_args += ["--exclude-tools", ",".join(self.config.disabled_tools)]
        if system_prompt:
            pi_args += ["--append-system-prompt", system_prompt]
        pi_wrapper = f"{agent_dir}/pi"
        await runtime.write(
            pi_wrapper,
            f'#!/bin/sh\nexec {NODE_BIN_DIR}/node {shlex.join(pi_args)} "$@"\n'.encode(),
        )
        await runtime.run(["chmod", "+x", pi_wrapper], {})
        env["PI_ACP_PI_COMMAND"] = pi_wrapper
        return ACPConfig(
            env=env,
            command=[
                "sh",
                "-eu",
                "-c",
                f'export PATH="{NODE_BIN_DIR}:$PATH"; exec "$@"',
                "pi",
                *ACP_COMMAND,
            ],
            prompt=prompt,
            # Pi's extension owns the task-scoped MCP configuration.
            mcp_urls={},
        )
