#!/usr/bin/env python3
"""
Test script for authentication system.

This script tests:
1. Login functionality
2. Token generation
3. Protected endpoint access
4. Invalid credentials handling

Usage:
    python test_auth.py
"""

import requests
import json
from pathlib import Path


BASE_URL = "http://localhost:5001"


def test_login_success():
    """Test successful login."""
    print("Test 1: Login with valid credentials...")
    
    session = requests.Session()
    response = session.post(
        f"{BASE_URL}/login",
        data={"username": "admin", "password": "admin123"},
        allow_redirects=False
    )
    
    if response.status_code in [200, 302]:
        print("  ✓ Login successful")
        return session
    else:
        print(f"  ✗ Login failed: {response.status_code}")
        return None


def test_login_failure():
    """Test login with invalid credentials."""
    print("\nTest 2: Login with invalid credentials...")
    
    response = requests.post(
        f"{BASE_URL}/login",
        data={"username": "admin", "password": "wrongpassword"},
        allow_redirects=False
    )
    
    if response.status_code == 200 and "Invalid username or password" in response.text:
        print("  ✓ Invalid credentials rejected correctly")
    else:
        print(f"  ✗ Unexpected response: {response.status_code}")


def test_protected_route_without_auth():
    """Test accessing protected route without authentication."""
    print("\nTest 3: Access protected route without authentication...")
    
    response = requests.get(f"{BASE_URL}/", allow_redirects=False)
    
    if response.status_code == 302 and "/login" in response.headers.get("Location", ""):
        print("  ✓ Redirect to login page")
    else:
        print(f"  ✗ Unexpected response: {response.status_code}")


def test_token_generation(session):
    """Test API token generation."""
    print("\nTest 4: Generate API token...")
    
    response = session.post(f"{BASE_URL}/api/generate-token")
    
    if response.status_code == 200:
        data = response.json()
        if "token" in data and "username" in data:
            print(f"  ✓ Token generated: {data['token'][:20]}...")
            return data["token"]
        else:
            print("  ✗ Invalid response format")
            return None
    else:
        print(f"  ✗ Token generation failed: {response.status_code}")
        return None


def test_api_with_token(token):
    """Test API endpoint with valid token."""
    print("\nTest 5: Access API with valid token...")
    
    headers = {"X-API-Token": token}
    
    # Test with a simple GET request (should fail with missing image, but auth should work)
    response = requests.post(
        f"{BASE_URL}/process",
        headers=headers
    )
    
    # Should fail with 400 (bad request) not 401 (unauthorized)
    if response.status_code == 400:
        print("  ✓ Token authentication successful (endpoint reachable)")
    elif response.status_code == 401:
        print("  ✗ Token authentication failed")
    else:
        print(f"  ℹ Unexpected status: {response.status_code}")


def test_api_without_token():
    """Test API endpoint without token."""
    print("\nTest 6: Access API without token...")
    
    response = requests.post(f"{BASE_URL}/process")
    
    if response.status_code == 401:
        error = response.json().get("error", "")
        if "Missing API token" in error:
            print("  ✓ Unauthorized access blocked correctly")
        else:
            print(f"  ℹ Unauthorized but unexpected error message: {error}")
    else:
        print(f"  ✗ Unexpected response: {response.status_code}")


def test_api_with_invalid_token():
    """Test API endpoint with invalid token."""
    print("\nTest 7: Access API with invalid token...")
    
    headers = {"X-API-Token": "invalid_token_12345"}
    response = requests.post(
        f"{BASE_URL}/process",
        headers=headers
    )
    
    if response.status_code == 401:
        error = response.json().get("error", "")
        if "Invalid API token" in error:
            print("  ✓ Invalid token rejected correctly")
        else:
            print(f"  ℹ Unauthorized but unexpected error message: {error}")
    else:
        print(f"  ✗ Unexpected response: {response.status_code}")


def test_logout(session):
    """Test logout functionality."""
    print("\nTest 8: Logout...")
    
    response = session.get(f"{BASE_URL}/logout", allow_redirects=False)
    
    if response.status_code == 302 and "/login" in response.headers.get("Location", ""):
        print("  ✓ Logout successful")
        
        # Try accessing protected route after logout
        response2 = session.get(f"{BASE_URL}/", allow_redirects=False)
        if response2.status_code == 302:
            print("  ✓ Session cleared (redirect to login)")
        else:
            print("  ✗ Session not cleared properly")
    else:
        print(f"  ✗ Logout failed: {response.status_code}")


def check_server_running():
    """Check if the server is running."""
    try:
        response = requests.get(f"{BASE_URL}/login", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def main():
    print("=" * 60)
    print("Authentication System Test Suite")
    print("=" * 60)
    
    # Check if server is running
    print("\nChecking if server is running...")
    if not check_server_running():
        print("❌ Server is not running!")
        print(f"   Please start the server: cd image_decomposition && python app.py")
        return
    
    print("✓ Server is running\n")
    
    # Run tests
    session = test_login_success()
    
    if session:
        test_login_failure()
        test_protected_route_without_auth()
        
        token = test_token_generation(session)
        
        if token:
            test_api_with_token(token)
            test_api_without_token()
            test_api_with_invalid_token()
        
        test_logout(session)
    
    print("\n" + "=" * 60)
    print("Test suite completed")
    print("=" * 60)


if __name__ == "__main__":
    main()
