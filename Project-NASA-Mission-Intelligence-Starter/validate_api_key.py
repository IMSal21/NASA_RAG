#!/usr/bin/env python3
"""
API Key Validation Script for OpenAI
Run this to check if your API key is valid.
"""

import requests
import sys

def validate_api_key(api_key):
    """Validate OpenAI API key"""
    if not api_key or api_key.strip() == "":
        print("❌ No API key provided")
        return False
    
    try:
        headers = {'Authorization': f'Bearer {api_key.strip()}'}
        response = requests.get('https://api.openai.com/v1/models', headers=headers, timeout=10)
        
        if response.status_code == 200:
            print("✅ API key is valid!")
            return True
        elif response.status_code == 401:
            print("❌ API key is invalid or expired")
            print(f"   Details: {response.json()}")
            return False
        elif response.status_code == 429:
            print("❌ Rate limit exceeded - try again later")
            return False
        else:
            print(f"❌ Unexpected error: {response.status_code} - {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("❌ Connection timeout - check your internet connection")
        return False
    except requests.exceptions.ConnectionError:
        print("❌ Connection error - check your internet connection")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python validate_api_key.py YOUR_API_KEY")
        print("Or set environment variable: export OPENAI_API_KEY=your_key")
        print("Then run: python validate_api_key.py $OPENAI_API_KEY")
        sys.exit(1)
    
    api_key = sys.argv[1]
    validate_api_key(api_key)
