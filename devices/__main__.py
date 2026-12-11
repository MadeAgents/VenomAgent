# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Run one device adapter as an independent venom-device/1 protocol client.

Built-in reference adapters: ``wonderbot`` and the hardware-free
``example``. Any other SDK can be plugged in without editing this package::

    python -m devices custom --adapter my_package.my_module:MyAdapter --profile my-robot
"""
from __future__ import annotations
import argparse
import asyncio
import importlib
import logging
import os
from pathlib import Path
import socket

from dotenv import load_dotenv


def default_backend_url():
    return f"https://localhost:{os.environ.get('WATER_UI_PORT') or '8765'}"


def load_custom_adapter(reference: str, *, config: str | None):
    """Instantiate ``module:Class``; the class receives ``config_dir`` when it accepts it."""
    module_name, _, class_name = str(reference or "").partition(":")
    if not module_name or not class_name:
        raise ValueError("--adapter must look like package.module:ClassName")
    adapter_class = getattr(importlib.import_module(module_name), class_name)
    try:
        return adapter_class(config_dir=config)
    except TypeError:
        return adapter_class()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("device", choices=("wonderbot", "example", "custom"))
    parser.add_argument("--backend", help="Backend URL; defaults to HTTPS localhost using WATER_UI_PORT (8765 if unset)")
    parser.add_argument("--device-id")
    parser.add_argument("--config", help="Machine-local YAML override")
    parser.add_argument("--ca-cert", help="Trusted backend CA/certificate PEM; loopback uses the local backend certificate automatically")
    parser.add_argument("--adapter", help="For `custom`: your adapter as package.module:ClassName")
    parser.add_argument("--profile", help="Deployment profile reported to the backend; defaults to the device name")
    args = parser.parse_args(argv)
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.device == "wonderbot":
        from devices.wonderbot.adapter import WonderBotAdapter
        from devices.wonderbot.config import load_wonderbot_config

        adapter = WonderBotAdapter(config=load_wonderbot_config(config_dir=args.config))
    elif args.device == "example":
        from devices.example.adapter import ExampleAdapter

        adapter = ExampleAdapter()
    else:
        try:
            adapter = load_custom_adapter(args.adapter, config=args.config)
        except (ValueError, ImportError, AttributeError) as exc:
            parser.error(str(exc))
    profile = str(args.profile or (args.device if args.device != "custom" else "")).strip()
    if not profile:
        parser.error("--profile is required with a custom adapter")
    from devices.common.client import DeviceClient

    try:
        client = DeviceClient(
            adapter,
            backend_url=args.backend or default_backend_url(),
            device_id=args.device_id or f"{profile}-{socket.gethostname().lower()}",
            profile=profile,
            device_type=profile,
            ca_cert=args.ca_cert,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    bind = getattr(adapter, "bind_skill_runtime", None)
    if callable(bind):
        from providers.llm.factory import create_visual_client_from_env
        from config import load_environment

        load_environment(override=False)
        bind(
            frame_provider=lambda: client.latest_jpeg,
            mission_provider=lambda: client.context.get("missions", {}).get("missions", ()),
            llm_client=create_visual_client_from_env(),
        )
    print(f"[device] starting {client.device_id} ({profile}) -> {client.backend_url}", flush=True)
    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
