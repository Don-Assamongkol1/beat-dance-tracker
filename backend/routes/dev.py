import pathlib

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()


@router.get("/api/dev/{name}")
async def dev_video(name: str):
    """Serve any video from test-data/ by stem name, without needing a hardcoded route per file.

    Matches the first file in test-data/ whose stem equals {name}, so adding a
    new test clip is as simple as dropping it in the folder.
    """
    # routes/ is one level deeper than main.py was, so we need an extra .parent to reach project root
    test_data = pathlib.Path(__file__).parent.parent.parent / "test-data"
    matches = [f for f in test_data.iterdir() if f.stem == name and f.is_file()]
    if not matches:
        raise HTTPException(status_code=404, detail=f"{name} not found in test-data/")
    return FileResponse(str(matches[0]), media_type="video/mp4")
