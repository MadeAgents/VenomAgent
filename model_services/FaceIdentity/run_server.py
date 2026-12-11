# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv


_THIS_DIR = Path(__file__).resolve().parent
load_dotenv(_THIS_DIR.parents[1] / ".env", override=False)


if __name__ == "__main__":
    uvicorn.run(
        "face_identity_web.app:app",
        host=os.environ.get("FACE_IDENTITY_HOST", "127.0.0.1"),
        port=int(os.environ.get("FACE_IDENTITY_PORT", "9765")),
        reload=False,
    )
