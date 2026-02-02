#!/bin/bash
# NASA RAG Chat - Environment Setup Script

echo "🚀 NASA RAG Chat Project - Environment Setup"
echo "=============================================="

# Check if OPENAI_API_KEY is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ OPENAI_API_KEY environment variable is not set!"
    echo ""
    echo "To set it temporarily for this session:"
    echo "   export OPENAI_API_KEY='your-api-key-here'"
    echo ""
    echo "To set it permanently, add this to your ~/.zshrc or ~/.bash_profile:"
    echo "   export OPENAI_API_KEY='your-api-key-here'"
    echo ""
    echo "Get your API key at: https://platform.openai.com/account/api-keys"
    exit 1
else
    echo "✅ OPENAI_API_KEY is set"
fi

# Check if required packages are installed
echo ""
echo "📦 Checking Python packages..."

python3 -c "
import sys
required_packages = ['openai', 'chromadb', 'streamlit', 'ragas', 'langchain_openai']
missing_packages = []

for package in required_packages:
    try:
        __import__(package.replace('_', ''))
        print(f'✅ {package}')
    except ImportError:
        missing_packages.append(package)
        print(f'❌ {package}')

if missing_packages:
    print('')
    print('❌ Missing packages. Install with:')
    print(f'   pip install {\" \".join(missing_packages)}')
    print('   Or run: pip install -r requirements.txt')
    exit 1
else:
    print('')
    print('✅ All required packages are installed')
"

# Run basic test
echo ""
echo "🧪 Running basic functionality test..."
python3 test_basic.py

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup complete! Ready to run the demo."
    echo ""
    echo "Next steps:"
    echo "   python demo.py              # Run full demo"
    echo "   streamlit run chat.py       # Launch chat interface"
else
    echo ""
    echo "❌ Basic test failed. Please check your installation."
    exit 1
fi