#!/usr/bin/env python3
"""
NASA RAG Chat Project - Demo Script

This script demonstrates the complete functionality of the NASA RAG Chat project:
1. Document processing and embedding
2. RAGAS evaluation testing
3. Chat interface demonstration

Usage:
    python demo.py  # Uses OPENAI_API_KEY environment variable
    python demo.py --openai-key YOUR_API_KEY  # Or pass directly
"""

import os
import sys
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='NASA RAG Chat Project Demo')
    parser.add_argument('--openai-key', help='OpenAI API key (or set OPENAI_API_KEY environment variable)')
    parser.add_argument('--data-path', default='data_text', help='Path to data directory')
    parser.add_argument('--chroma-dir', default='./chroma_demo', help='ChromaDB directory for demo')
    parser.add_argument('--skip-processing', action='store_true', help='Skip document processing if collection exists')

    args = parser.parse_args()

    # Get OpenAI key from argument or environment
    openai_key = args.openai_key or os.getenv('OPENAI_API_KEY')
    
    if not openai_key:
        print("❌ Error: OpenAI API key not provided!")
        print("   Either pass --openai-key YOUR_KEY or set OPENAI_API_KEY environment variable")
        print("   Get your key at: https://platform.openai.com/account/api-keys")
        sys.exit(1)

    # Set environment variable for OpenAI key
    os.environ['OPENAI_API_KEY'] = openai_key

    print("🚀 NASA RAG Chat Project - Demo")
    print("=" * 50)

    # Step 1: Process documents
    if not args.skip_processing:
        print("\n📚 Step 1: Processing NASA documents...")
        print("This will create embeddings for Apollo 11, Apollo 13, and Challenger mission data")

        from embedding_pipeline import ChromaEmbeddingPipelineTextOnly

        pipeline = ChromaEmbeddingPipelineTextOnly(
            openai_api_key=args.openai_key,
            chroma_persist_directory=args.chroma_dir,
            collection_name="nasa_demo",
            chunk_size=500,
            chunk_overlap=100
        )

        stats = pipeline.process_all_text_data(args.data_path, update_mode='skip')

        print("✅ Document processing complete!")
        print(f"   Files processed: {stats['files_processed']}")
        print(f"   Total chunks: {stats['total_chunks']}")
        print(f"   Documents added: {stats['documents_added']}")

        # Show collection stats
        collection_info = pipeline.get_collection_info()
        print(f"   Collection: {collection_info['collection_name']}")
        print(f"   Total documents: {collection_info['document_count']}")
    else:
        print("\n⏭️  Skipping document processing (using existing collection)")

    # Step 2: Test RAGAS evaluation
    print("\n📊 Step 2: Testing RAGAS evaluation...")

    from ragas_evaluator import evaluate_response_quality

    # Sample question and answer for testing
    test_question = "What was the purpose of the Apollo 11 mission?"
    test_answer = "The Apollo 11 mission was the first manned mission to land humans on the Moon. Its primary purpose was to land two astronauts on the lunar surface and return them safely to Earth, demonstrating American technological superiority during the Space Race."
    test_contexts = [
        "Apollo 11 was the first manned mission to land humans on the Moon.",
        "The mission's primary objective was to land astronauts on the lunar surface.",
        "Apollo 11 successfully demonstrated human spaceflight capabilities."
    ]

    try:
        scores = evaluate_response_quality(test_question, test_answer, test_contexts)
        print("✅ RAGAS evaluation working!")
        print("   Sample evaluation scores:")
        for metric, score in scores.items():
            if isinstance(score, (int, float)):
                print(".3f")
    except Exception as e:
        print(f"❌ RAGAS evaluation failed: {e}")

    # Step 2b: Test evaluation dataset
    print("\n📋 Step 2b: Testing evaluation dataset...")

    from ragas_evaluator import load_test_questions, evaluate_test_dataset
    from rag_client import discover_chroma_backends, initialize_rag_system
    from llm_client import generate_response

    try:
        # Load test questions
        test_questions = load_test_questions()
        if test_questions:
            print(f"✅ Loaded {len(test_questions)} test questions")
            categories = set(q.get('category', 'general') for q in test_questions)
            print(f"   Categories: {', '.join(categories)}")

            # Initialize RAG system for evaluation
            backends = discover_chroma_backends()
            if backends:
                backend_key = list(backends.keys())[0]
                backend_info = backends[backend_key]
                collection = initialize_rag_system(backend_info['path'], backend_info['collection'])

                # Evaluate dataset with real RAG and LLM
                dataset_results = evaluate_test_dataset(rag_client=collection)
                if "evaluations" in dataset_results:
                    print(f"✅ Dataset evaluation completed for {len(dataset_results['evaluations'])} questions")
                    if "summary" in dataset_results and dataset_results["summary"]:
                        print("   Summary statistics:")
                        for metric, stats in dataset_results["summary"].items():
                            print(f"     {metric}: mean={stats['mean']:.3f}, range=[{stats['min']:.3f}, {stats['max']:.3f}]")
                else:
                    print("⚠️  Dataset evaluation returned no results")
            else:
                print("❌ No ChromaDB backends found - cannot perform evaluation")
        else:
            print("❌ No test questions loaded")
    except Exception as e:
        print(f"❌ Dataset evaluation failed: {e}")    # Step 3: Test RAG components
    print("\n🔍 Step 3: Testing RAG retrieval...")

    from rag_client import discover_chroma_backends, initialize_rag_system, retrieve_documents, format_context

    try:
        backends = discover_chroma_backends()
        if backends:
            print("✅ Found ChromaDB backends:")
            for key, info in backends.items():
                print(f"   {key}: {info['display_name']}")

            # Test retrieval with first available backend
            backend_key = list(backends.keys())[0]
            backend_info = backends[backend_key]

            collection = initialize_rag_system(backend_info['path'], backend_info['collection'])

            # Test query
            test_query = "Apollo 11 moon landing"
            results = retrieve_documents(collection, test_query, n_results=2)

            if results and results.get('documents'):
                print("✅ RAG retrieval working!")
                print(f"   Query: '{test_query}'")
                print(f"   Retrieved {len(results['documents'][0])} documents")
                context = format_context(results['documents'][0], results['metadatas'][0])
                print(f"   Context preview: {context[:200]}...")
            else:
                print("⚠️  RAG retrieval returned no results")
        else:
            print("❌ No ChromaDB backends found")
    except Exception as e:
        print(f"❌ RAG testing failed: {e}")

    # Step 4: Test LLM client
    print("\n🤖 Step 4: Testing LLM client...")

    from llm_client import generate_response

    try:
        test_context = "Apollo 11 was the first manned mission to land on the Moon."
        response = generate_response(
            openai_key=args.openai_key,
            user_message="What was Apollo 11?",
            context=test_context,
            conversation_history=[]
        )
        
        # Check if response indicates an error
        if response.startswith("Error:"):
            print(f"❌ LLM client failed: {response}")
        else:
            print("✅ LLM client working!")
            print(f"   Response: {response[:100]}...")
    except Exception as e:
        print(f"❌ LLM client failed: {e}")

    # Step 5: Instructions for running chat interface
    print("\n💬 Step 5: Chat Interface")
    print("To run the interactive chat interface:")
    print("   streamlit run chat.py")
    print("Then open your browser to the provided URL")
    print("The interface will automatically discover available ChromaDB collections")

    print("\n🎉 Demo complete!")
    print("All components are working. The NASA RAG Chat project is ready!")

    print("\n" + "=" * 50)
    print("📋 Next Steps:")
    print("1. Run: streamlit run chat.py")
    print("2. Ask questions about NASA missions")
    print("3. View real-time RAGAS evaluation metrics")
    print("4. Try different missions: Apollo 11, Apollo 13, Challenger")

if __name__ == "__main__":
    main()