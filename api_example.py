#!/usr/bin/env python3
"""
Example script demonstrating API authentication and usage.

This script shows how to:
1. Generate an API token (using login credentials)
2. Use the token to process images
3. Download the results

Usage:
    python api_example.py --username admin --password admin123 --image test.png
"""

import argparse
import requests
from pathlib import Path


BASE_URL = "http://localhost:5001"


def login_and_get_token(username: str, password: str) -> str:
    """Login and generate a new API token.
    
    Args:
        username: User's username
        password: User's password
    
    Returns:
        API token string
    
    Raises:
        Exception: If login fails or token generation fails
    """
    # Create a session to maintain cookies
    session = requests.Session()
    
    # Login
    login_response = session.post(
        f"{BASE_URL}/login",
        data={"username": username, "password": password},
        allow_redirects=False
    )
    
    if login_response.status_code not in [200, 302]:
        raise Exception(f"Login failed: {login_response.status_code}")
    
    print(f"✓ Logged in as {username}")
    
    # Generate API token
    token_response = session.post(f"{BASE_URL}/api/generate-token")
    
    if token_response.status_code != 200:
        raise Exception(f"Token generation failed: {token_response.status_code}")
    
    token_data = token_response.json()
    token = token_data["token"]
    
    print(f"✓ API token generated: {token[:20]}...")
    return token


def process_image_coloring(token: str, image_path: Path) -> bytes:
    """Process an image for coloring decomposition.
    
    Args:
        token: API token
        image_path: Path to the image file
    
    Returns:
        Preview image bytes
    
    Raises:
        Exception: If processing fails
    """
    headers = {"X-API-Token": token}
    
    with open(image_path, "rb") as f:
        files = {"image": f}
        response = requests.post(
            f"{BASE_URL}/process",
            headers=headers,
            files=files
        )
    
    if response.status_code != 200:
        error = response.json().get("error", "Unknown error")
        raise Exception(f"Processing failed: {error}")
    
    print(f"✓ Image processed successfully")
    return response.content


def download_result_zip(token: str, output_path: Path):
    """Download the result ZIP file.
    
    Args:
        token: API token
        output_path: Path where to save the ZIP file
    
    Raises:
        Exception: If download fails
    """
    headers = {"X-API-Token": token}
    
    response = requests.get(
        f"{BASE_URL}/download-zip",
        headers=headers
    )
    
    if response.status_code != 200:
        error = response.json().get("error", "Unknown error")
        raise Exception(f"Download failed: {error}")
    
    with open(output_path, "wb") as f:
        f.write(response.content)
    
    print(f"✓ Results downloaded to {output_path}")


def process_image_line(token: str, image_path: Path) -> bytes:
    """Process an image for line layer extraction.
    
    Args:
        token: API token
        image_path: Path to the image file
    
    Returns:
        Preview image bytes
    
    Raises:
        Exception: If processing fails
    """
    headers = {"X-API-Token": token}
    
    with open(image_path, "rb") as f:
        files = {"image": f}
        response = requests.post(
            f"{BASE_URL}/process-line",
            headers=headers,
            files=files
        )
    
    if response.status_code != 200:
        error = response.json().get("error", "Unknown error")
        raise Exception(f"Line processing failed: {error}")
    
    print(f"✓ Line extraction completed successfully")
    return response.content


def download_line_zip(token: str, output_path: Path):
    """Download the line extraction result ZIP file.
    
    Args:
        token: API token
        output_path: Path where to save the ZIP file
    
    Raises:
        Exception: If download fails
    """
    headers = {"X-API-Token": token}
    
    response = requests.get(
        f"{BASE_URL}/download-line-zip",
        headers=headers
    )
    
    if response.status_code != 200:
        error = response.json().get("error", "Unknown error")
        raise Exception(f"Download failed: {error}")
    
    with open(output_path, "wb") as f:
        f.write(response.content)
    
    print(f"✓ Line results downloaded to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="API Example for Image Decomposition Tools")
    parser.add_argument("--username", required=True, help="Username for authentication")
    parser.add_argument("--password", required=True, help="Password for authentication")
    parser.add_argument("--image", required=True, help="Path to image file to process")
    parser.add_argument("--token", help="Existing API token (skip login if provided)")
    parser.add_argument("--mode", choices=["coloring", "line"], default="coloring",
                       help="Processing mode: coloring or line (default: coloring)")
    parser.add_argument("--output-preview", default="preview.png", 
                       help="Output path for preview image")
    parser.add_argument("--output-zip", default="result.zip",
                       help="Output path for result ZIP")
    
    args = parser.parse_args()
    
    # Get or generate token
    if args.token:
        print(f"Using provided token: {args.token[:20]}...")
        token = args.token
    else:
        print("Generating new API token...")
        token = login_and_get_token(args.username, args.password)
        print(f"\n💾 Save this token for future use:")
        print(f"   {token}\n")
    
    # Process image
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Error: Image file not found: {image_path}")
        return
    
    print(f"\nProcessing image: {image_path}")
    
    try:
        if args.mode == "coloring":
            # Coloring decomposition
            preview_data = process_image_coloring(token, image_path)
            
            # Save preview
            with open(args.output_preview, "wb") as f:
                f.write(preview_data)
            print(f"✓ Preview saved to {args.output_preview}")
            
            # Download ZIP
            download_result_zip(token, Path(args.output_zip))
            
        else:  # line mode
            # Line layer extraction
            preview_data = process_image_line(token, image_path)
            
            # Save preview
            with open(args.output_preview, "wb") as f:
                f.write(preview_data)
            print(f"✓ Preview saved to {args.output_preview}")
            
            # Download ZIP
            download_line_zip(token, Path(args.output_zip))
        
        print("\n✅ Processing complete!")
        print(f"   Preview: {args.output_preview}")
        print(f"   Results: {args.output_zip}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return


if __name__ == "__main__":
    main()
