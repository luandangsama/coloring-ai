# Authentication & Security Guide

## Overview

The Image Decomposition Tools application now includes a comprehensive security layer with:
- **Username/Password authentication** for web UI access
- **API token authentication** for programmatic API access
- **Session management** for maintaining user state
- **Secure password hashing** using SHA-256

## Web UI Authentication

### Login
1. Navigate to `http://localhost:5001/`
2. You will be redirected to the login page if not authenticated
3. Enter your credentials:
   - **Default Username:** `admin`
   - **Default Password:** `admin123`
4. Click "Login" to access the application

### Logout
- Click the "Logout" button in the top-right corner of the interface
- This will end your session and redirect you to the login page

## API Token Authentication

### Generating an API Token

**Via Web Interface:**
1. Log in to the web interface
2. Click "Generate API Token" button in the top-right corner
3. A new token will be displayed - **copy and save it securely**
4. You won't be able to see this token again!

**Via API:**
```bash
# First, log in and get a session cookie
curl -c cookies.txt -X POST http://localhost:5001/login \
  -d "username=admin&password=admin123"

# Then generate a token
curl -b cookies.txt -X POST http://localhost:5001/api/generate-token
```

### Using API Tokens

Include your API token in the `X-API-Token` header for all API requests:

**cURL Example:**
```bash
# Process an image for coloring decomposition
curl -X POST http://localhost:5001/process \
  -H "X-API-Token: YOUR_TOKEN_HERE" \
  -F "image=@image.png" \
  --output result.png

# Download the result ZIP
curl -X GET http://localhost:5001/download-zip \
  -H "X-API-Token: YOUR_TOKEN_HERE" \
  --output result.zip
```

**Python Example:**
```python
import requests

# Your API token
API_TOKEN = "YOUR_TOKEN_HERE"
BASE_URL = "http://localhost:5001"

# Set up headers
headers = {"X-API-Token": API_TOKEN}

# Process an image
with open("image.png", "rb") as f:
    files = {"image": f}
    response = requests.post(
        f"{BASE_URL}/process",
        headers=headers,
        files=files
    )
    
    if response.status_code == 200:
        # Save the preview image
        with open("preview.png", "wb") as out:
            out.write(response.content)
        print("Image processed successfully")
    else:
        print(f"Error: {response.json()}")

# Download the ZIP file
response = requests.get(
    f"{BASE_URL}/download-zip",
    headers=headers
)

if response.status_code == 200:
    with open("result.zip", "wb") as f:
        f.write(response.content)
    print("ZIP downloaded successfully")
```

**JavaScript Example:**
```javascript
const API_TOKEN = 'YOUR_TOKEN_HERE';
const BASE_URL = 'http://localhost:5001';

async function processImage(imageFile) {
    const formData = new FormData();
    formData.append('image', imageFile);
    
    const response = await fetch(`${BASE_URL}/process`, {
        method: 'POST',
        headers: {
            'X-API-Token': API_TOKEN
        },
        body: formData
    });
    
    if (response.ok) {
        const blob = await response.blob();
        return blob;
    } else {
        const error = await response.json();
        throw new Error(error.error);
    }
}
```

## Protected Endpoints

All processing endpoints now require authentication:

### Web UI Endpoints (Session-based)
- `GET /` - Main interface (requires login)
- `GET /logout` - Logout (requires login)
- `GET|POST /api/generate-token` - Generate API token (requires login)
- `GET /api/tokens` - List user's API tokens (requires login)

### API Endpoints (Token or Session-based)
- `POST /process` - Coloring layer decomposition
- `GET /download-zip` - Download coloring results
- `POST /process-line` - Line layer extraction
- `GET /download-line-zip` - Download line results

### Public Endpoints
- `GET /login` - Login page
- `POST /login` - Login submission

## User Management

### User Configuration File

Users are stored in `image_decomposition/users.json`:

```json
{
  "admin": {
    "password_hash": "240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9"
  }
}
```

### Adding New Users

1. Generate a SHA-256 hash of the password:
```python
import hashlib
password = "your_new_password"
password_hash = hashlib.sha256(password.encode()).hexdigest()
print(password_hash)
```

2. Add the new user to `users.json`:
```json
{
  "admin": {
    "password_hash": "240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9"
  },
  "newuser": {
    "password_hash": "GENERATED_HASH_HERE"
  }
}
```

### Changing Passwords

1. Generate a new SHA-256 hash (see above)
2. Update the `password_hash` field for the user in `users.json`
3. Restart the application

### API Token Storage

API tokens are stored in `image_decomposition/api_tokens.json`:

```json
{
  "token_string_here": {
    "username": "admin",
    "created_at": "2026-01-11T12:00:00"
  }
}
```

To revoke a token, simply remove it from this file.

## Security Best Practices

1. **Change Default Credentials:** Immediately change the default admin password in production
2. **Secure Token Storage:** Store API tokens securely (e.g., environment variables, secrets manager)
3. **HTTPS:** Use HTTPS in production to encrypt credentials and tokens in transit
4. **Token Rotation:** Periodically generate new API tokens and revoke old ones
5. **Access Control:** Create separate user accounts for different team members
6. **File Permissions:** Ensure `users.json` and `api_tokens.json` have appropriate file permissions

## Error Responses

### Missing API Token
```json
{
  "error": "Missing API token. Include X-API-Token header."
}
```
**Status Code:** 401

### Invalid API Token
```json
{
  "error": "Invalid API token"
}
```
**Status Code:** 401

### Unauthorized (Web UI)
- Redirects to `/login` page with next parameter

## Installation

The authentication system requires Flask-Login:

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install Flask-Login==0.6.3
```

## Running the Application

```bash
cd image_decomposition
python app.py
```

The application will:
1. Create `users.json` with default admin user if it doesn't exist
2. Create empty `api_tokens.json` for token storage
3. Start on `http://localhost:5001`

## Troubleshooting

### "Invalid username or password"
- Verify credentials in `users.json`
- Ensure password hash matches the actual password
- Check for typos in username

### "Missing API token"
- Include `X-API-Token` header in your request
- Verify the header name is exactly `X-API-Token`

### "Invalid API token"
- Check that the token exists in `api_tokens.json`
- Generate a new token if needed
- Ensure token hasn't been revoked

### Session Issues
- Clear browser cookies and log in again
- Check that `app.secret_key` is set in app.py
- Verify Flask session middleware is working

## Advanced Configuration

### Custom Secret Key

For production, set a persistent secret key:

```python
# In app.py
app.secret_key = "your-secure-secret-key-here"
# Or from environment variable
app.secret_key = os.environ.get('FLASK_SECRET_KEY', os.urandom(24))
```

### Token Expiration (Optional Enhancement)

To add token expiration, modify the `require_api_token` decorator:

```python
from datetime import datetime, timedelta

def require_api_token(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if current_user.is_authenticated:
            return f(*args, **kwargs)
        
        token = request.headers.get('X-API-Token')
        if not token:
            return jsonify({"error": "Missing API token"}), 401
        
        api_tokens = load_api_tokens()
        if token not in api_tokens:
            return jsonify({"error": "Invalid API token"}), 401
        
        # Check expiration (e.g., 30 days)
        created_at = datetime.fromisoformat(api_tokens[token]["created_at"])
        if datetime.now() - created_at > timedelta(days=30):
            return jsonify({"error": "Token expired"}), 401
        
        return f(*args, **kwargs)
    return decorated_function
```

## Support

For issues or questions about authentication, check:
1. Application logs for detailed error messages
2. `users.json` and `api_tokens.json` file integrity
3. Flask-Login installation and configuration
4. Browser console for client-side errors
