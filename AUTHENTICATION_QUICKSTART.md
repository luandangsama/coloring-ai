# Quick Start - Authentication

## Default Login Credentials

**Username:** `admin`  
**Password:** `admin123`

## For Web UI Users

1. Visit `http://localhost:5001/`
2. Log in with the credentials above
3. Use the interface normally
4. Click "Logout" when done

## For API Users

### Step 1: Generate an API Token

**Option A: Via Web UI**
1. Log in to the web interface
2. Click "Generate API Token" button
3. Copy and save the token securely

**Option B: Via cURL**
```bash
# Login and save session
curl -c cookies.txt -X POST http://localhost:5001/login \
  -d "username=admin&password=admin123"

# Generate token
curl -b cookies.txt http://localhost:5001/api/generate-token
```

### Step 2: Use the Token in Your API Calls

```bash
# Example: Process an image
curl -X POST http://localhost:5001/process \
  -H "X-API-Token: YOUR_TOKEN_HERE" \
  -F "image=@image.png" \
  -o result.png
```

## Changing the Default Password

1. Generate a new password hash:
```python
import hashlib
new_password = "your_secure_password"
hash = hashlib.sha256(new_password.encode()).hexdigest()
print(hash)
```

2. Update `image_decomposition/users.json`:
```json
{
  "admin": {
    "password_hash": "YOUR_NEW_HASH_HERE"
  }
}
```

3. Restart the application

## Adding More Users

Edit `image_decomposition/users.json` and add new entries:
```json
{
  "admin": {
    "password_hash": "240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9"
  },
  "user2": {
    "password_hash": "GENERATED_HASH_FOR_USER2"
  }
}
```

## Security Notes

⚠️ **Important:**
- Change the default password immediately in production
- Store API tokens securely
- Use HTTPS in production environments
- Never commit `users.json` or `api_tokens.json` to version control with real credentials

For detailed documentation, see [AUTHENTICATION.md](AUTHENTICATION.md)
