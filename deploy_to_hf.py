"""
Deploy AccidentAI to Hugging Face Spaces.

Usage:
    1. Go to https://huggingface.co/settings/tokens
    2. Create a new token with "Write" permission
    3. Run: python deploy_to_hf.py
    4. Paste your token when prompted
"""
import os
from huggingface_hub import HfApi, create_repo

# --- Configuration ---
SPACE_NAME = "AccidentAI"  # Change this if you want a different name
FILES_TO_UPLOAD = [
    "streamlit_app.py",
    "requirements.txt",
    "README.md",
    "Dockerfile",
    "app/main.py",
    "app/model.py",
    "app/utils.py",
    "app/__init__.py",
    "model/best.pt",
    ".streamlit/config.toml",
]

def main():
    token = input("Paste your HuggingFace token (write access): ").strip()
    if not token:
        print("No token provided. Exiting.")
        return

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"

    print(f"\n📦 Creating Space: {repo_id}")
    try:
        create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="streamlit",
            token=token,
            exist_ok=True,
        )
        print(f"✅ Space created/exists: https://huggingface.co/spaces/{repo_id}")
    except Exception as e:
        print(f"⚠️  Could not create space: {e}")
        print("Trying to upload anyway...")

    # Create empty __init__.py for app package
    init_path = os.path.join("app", "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, "w") as f:
            f.write("")

    print("\n📤 Uploading files...")
    for filepath in FILES_TO_UPLOAD:
        if not os.path.exists(filepath):
            print(f"   ⏭️  Skipping {filepath} (not found)")
            continue
        print(f"   📄 {filepath}...", end=" ")
        try:
            api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=filepath,
                repo_id=repo_id,
                repo_type="space",
                token=token,
            )
            print("✅")
        except Exception as e:
            print(f"❌ {e}")

    print(f"\n🎉 Done! Your Space is at:")
    print(f"   https://huggingface.co/spaces/{repo_id}")
    print(f"\n⏳ It may take 2-5 minutes to build. Check the 'Logs' tab if there are issues.")


if __name__ == "__main__":
    main()
