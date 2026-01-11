# Security Implementation Summary

## What Was Added

A comprehensive security layer has been added to the Image Decomposition Tools application with:

### 1. **Authentication System**
- Username/password login for web UI access
- Session-based authentication using Flask-Login
- Secure password hashing with SHA-256
- Protected routes requiring authentication

### 2. **API Token System**
- Token generation for programmatic API access
- Token-based authentication via `X-API-Token` header
- Token management and storage
- Support for multiple tokens per user

### 3. **User Management**
- JSON-based user configuration (`users.json`)
- Default admin user (username: `admin`, password: `admin123`)
- Easy user addition and password changes
- Secure password hashing

## Files Created

### New Templates
- **`templates/login.html`** - Beautiful login page with form validation
- **`templates/token.html`** - API token display page with usage examples

### New Configuration Files
- **`users.json`** - User credentials storage (gitignored)
- **`api_tokens.json`** - API token storage (gitignored)

### Documentation
- **`AUTHENTICATION.md`** - Complete authentication documentation with examples
- **`AUTHENTICATION_QUICKSTART.md`** - Quick reference for getting started
- **`api_example.py`** - Python script demonstrating API usage
- **`test_auth.py`** - Test suite for authentication system

## Files Modified

### 1. **`app.py`**
Added:
- Flask-Login integration
- User management functions
- Login/logout routes
- Token generation endpoints
- Authentication decorators (`@login_required`, `@require_api_token`)
- Protected all processing endpoints

### 2. **`requirements.txt`**
Added:
- `Flask-Login==0.6.3` - For session-based authentication

### 3. **`templates/index.html`**
Added:
- User display in header
- Logout button
- Generate API Token button

### 4. **`.gitignore`**
Added:
- `image_decomposition/users.json`
- `image_decomposition/api_tokens.json`

### 5. **`README.md`**
Added:
- Security & Authentication section in features
- Authentication documentation links
- Login instructions

## Security Features

### Password Security
- SHA-256 hashing for password storage
- No plaintext passwords stored
- Secure password verification

### Session Security
- Flask session management with secret key
- Automatic session cleanup on logout
- Session-based authentication for web UI

### API Security
- Token-based authentication for API access
- Tokens stored securely in JSON file
- Support for token revocation

### Route Protection
- All processing endpoints require authentication
- Web UI redirects to login if not authenticated
- API returns 401 for unauthorized requests

## How It Works

### Web UI Flow
1. User visits any protected route (e.g., `/`)
2. If not logged in, redirected to `/login`
3. User enters username and password
4. On success, session created and redirected to requested page
5. User can logout anytime, clearing session

### API Flow
1. User logs in via web UI or API
2. Generates API token via `/api/generate-token`
3. Includes token in `X-API-Token` header for API requests
4. Token validated on each request
5. Access granted if token is valid

### Dual Authentication
- Routes accept both session-based (web UI) and token-based (API) auth
- `@require_api_token` decorator checks both authentication methods
- Flexibility for different use cases

## Installation Instructions

### 1. Install Dependencies
```bash
cd /home/necphy/luan/coloring-ai
pip install Flask-Login==0.6.3
# Or install all dependencies
pip install -r requirements.txt
```

### 2. Start the Application
```bash
cd image_decomposition
python app.py
```

The application will automatically:
- Create `users.json` with default admin user
- Create empty `api_tokens.json`
- Start on http://localhost:5001

### 3. Test the System
```bash
# Run the authentication test suite
cd /home/necphy/luan/coloring-ai
python test_auth.py
```

## Quick Testing

### Test Web Login
1. Open browser to http://localhost:5001
2. You should be redirected to login page
3. Login with `admin` / `admin123`
4. You should see the main interface

### Test API Access
```bash
# Generate token (after logging in via web UI)
# Or use the API example script:
cd /home/necphy/luan/coloring-ai
python api_example.py --username admin --password admin123 --image path/to/image.png
```

## Default Credentials

**⚠️ IMPORTANT: Change these immediately in production!**

- **Username:** `admin`
- **Password:** `admin123`
- **Password Hash:** `240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9`

## Security Recommendations

1. **Change Default Password Immediately**
   - See AUTHENTICATION.md for instructions
   - Use a strong, unique password

2. **Secure File Permissions**
   ```bash
   chmod 600 image_decomposition/users.json
   chmod 600 image_decomposition/api_tokens.json
   ```

3. **Use HTTPS in Production**
   - Deploy behind a reverse proxy (nginx, Apache)
   - Use SSL/TLS certificates
   - Never send credentials over plain HTTP

4. **Regular Token Rotation**
   - Generate new tokens periodically
   - Revoke old tokens by removing from api_tokens.json

5. **Backup Configuration**
   - Back up users.json securely
   - Don't commit to version control (already in .gitignore)

## API Endpoints

### Authentication Endpoints
- `GET /login` - Display login page
- `POST /login` - Process login credentials
- `GET /logout` - Logout and clear session
- `GET|POST /api/generate-token` - Generate new API token (requires login)
- `GET /api/tokens` - List user's API tokens (requires login)

### Protected Endpoints (require auth)
- `GET /` - Main interface
- `POST /process` - Coloring decomposition
- `GET /download-zip` - Download coloring results
- `POST /process-line` - Line layer extraction
- `GET /download-line-zip` - Download line results

## Troubleshooting

### "Import flask_login could not be resolved"
```bash
pip install Flask-Login==0.6.3
```

### Can't log in with default credentials
1. Check if users.json exists in image_decomposition/
2. Verify password hash matches
3. Check app logs for errors

### API token not working
1. Verify token exists in api_tokens.json
2. Check header name is exactly `X-API-Token`
3. Ensure token wasn't accidentally modified (no spaces/newlines)

### Session issues
1. Clear browser cookies
2. Restart the Flask application
3. Check that app.secret_key is set

## Next Steps

1. **Change the default password**
2. **Generate your first API token**
3. **Test with the example scripts**
4. **Read the full documentation** (AUTHENTICATION.md)
5. **Deploy with HTTPS** in production

## Additional Resources

- **Full Documentation:** [AUTHENTICATION.md](AUTHENTICATION.md)
- **Quick Start:** [AUTHENTICATION_QUICKSTART.md](AUTHENTICATION_QUICKSTART.md)
- **API Example:** [api_example.py](api_example.py)
- **Test Suite:** [test_auth.py](test_auth.py)

---

**Implementation Complete!** 🎉

The application now has a secure authentication layer for both web UI and API access.
