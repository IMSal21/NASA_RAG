#!/usr/bin/env python3
"""
Quick Test Script - No API Key Required

This script tests the basic imports and structure without requiring API keys.
Run this first to verify your installation is correct.
"""

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")

    try:
        import embedding_pipeline
        print("✅ embedding_pipeline imported")
    except ImportError as e:
        print(f"❌ embedding_pipeline import failed: {e}")
        return False

    try:
        import ragas_evaluator
        print("✅ ragas_evaluator imported")
    except ImportError as e:
        print(f"❌ ragas_evaluator import failed: {e}")
        return False

    try:
        import rag_client
        print("✅ rag_client imported")
    except ImportError as e:
        print(f"❌ rag_client import failed: {e}")
        return False

    try:
        import llm_client
        print("✅ llm_client imported")
    except ImportError as e:
        print(f"❌ llm_client import failed: {e}")
        return False

    try:
        import chat
        print("✅ chat imported")
    except ImportError as e:
        print(f"❌ chat import failed: {e}")
        return False

    return True

def test_classes():
    """Test that classes can be instantiated (without API calls)"""
    print("\nTesting class instantiation...")

    try:
        from embedding_pipeline import ChromaEmbeddingPipelineTextOnly
        # Don't actually instantiate without API key
        print("✅ ChromaEmbeddingPipelineTextOnly class available")
    except Exception as e:
        print(f"❌ ChromaEmbeddingPipelineTextOnly failed: {e}")
        return False

    try:
        from ragas_evaluator import evaluate_response_quality
        print("✅ evaluate_response_quality function available")
    except Exception as e:
        print(f"❌ evaluate_response_quality failed: {e}")
        return False

    return True

def test_data_discovery():
    """Test data directory discovery"""
    print("\nTesting data discovery...")

    from pathlib import Path
    data_path = Path("data_text")

    if data_path.exists():
        print("✅ data_text directory found")

        missions = [d.name for d in data_path.iterdir() if d.is_dir()]
        print(f"   Found missions: {missions}")

        total_files = 0
        for mission_dir in data_path.iterdir():
            if mission_dir.is_dir():
                txt_files = list(mission_dir.glob("*.txt"))
                print(f"   {mission_dir.name}: {len(txt_files)} text files")
                total_files += len(txt_files)

        print(f"   Total text files: {total_files}")
        return True
    else:
        print("❌ data_text directory not found")
        return False

def main():
    print("🧪 NASA RAG Chat - Quick Test (No API Key Required)")
    print("=" * 55)

    all_passed = True

    # Test imports
    if not test_imports():
        all_passed = False

    # Test classes
    if not test_classes():
        all_passed = False

    # Test data discovery
    if not test_data_discovery():
        all_passed = False

    print("\n" + "=" * 55)
    if all_passed:
        print("🎉 All basic tests passed!")
        print("\nNext steps:")
        print("1. Get an OpenAI API key from https://platform.openai.com/")
        print("2. Run: python demo.py --openai-key YOUR_API_KEY")
        print("3. Then run: streamlit run chat.py")
    else:
        print("❌ Some tests failed. Please check your installation.")
        print("Make sure to run: pip install -r requirements.txt")

if __name__ == "__main__":
    main()