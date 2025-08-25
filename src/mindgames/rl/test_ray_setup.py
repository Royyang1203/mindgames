"""
測試 Ray RLlib 設置和環境是否正常工作

這個腳本會檢查：
1. Ray 和 RLlib 是否正確安裝
2. 環境是否可以正常創建和運行
3. 配置文件是否可以正確解析
4. 基本的訓練循環是否可以運行
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))


def test_imports():
    """測試必要的導入"""
    print("Testing imports...")

    try:
        import ray

        print("✅ Ray imported successfully")
    except ImportError as e:
        print(f"❌ Ray import failed: {e}")
        return False

    try:
        from ray.rllib.algorithms.ppo import PPO, PPOConfig

        print("✅ RLlib PPO imported successfully")
    except ImportError as e:
        print(f"❌ RLlib PPO import failed: {e}")
        return False

    try:
        import torch

        print(f"✅ PyTorch imported successfully (version: {torch.__version__})")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False

    try:
        import yaml

        print("✅ YAML imported successfully")
    except ImportError as e:
        print(f"❌ YAML import failed: {e}")
        return False

    try:
        from envs.marl_blotto import SimultaneousBlottoEnv

        print("✅ MARL Blotto environment imported successfully")
    except ImportError as e:
        print(f"❌ MARL Blotto environment import failed: {e}")
        return False

    return True


def test_environment():
    """測試環境是否正常工作"""
    print("\nTesting environment...")

    try:
        from envs.marl_blotto import SimultaneousBlottoEnv

        # Create environment
        env = SimultaneousBlottoEnv(num_fields=3, num_total_units=20, num_rounds=5)
        print("✅ Environment created successfully")
        print(f"   Agents: {env.agents}")
        print(f"   Action space: {env.action_space}")
        print(f"   Observation space: {env.observation_space}")

        # Test reset
        obs, info = env.reset()
        print("✅ Environment reset successfully")
        print(f"   Initial observations: {list(obs.keys())}")

        # Test step
        actions = {
            "player_0": env.action_space["player_0"].sample(),
            "player_1": env.action_space["player_1"].sample(),
        }
        obs, rewards, terminated, truncated, info = env.step(actions)
        print("✅ Environment step executed successfully")
        print(f"   Rewards: {rewards}")
        print(f"   Terminated: {terminated}")

        return True

    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return False


def test_rllib_wrapper():
    """測試 RLlib 包裝器"""
    print("\nTesting RLlib wrapper...")

    try:
        from train_mappo_ray import RLlibBlottoEnv

        # Create wrapped environment
        config = {
            "env_config": {"num_fields": 3, "num_total_units": 20, "num_rounds": 5}
        }

        env = RLlibBlottoEnv(config)
        print("✅ RLlib wrapper created successfully")

        # Test reset
        obs, info = env.reset()
        print("✅ RLlib wrapper reset successfully")

        # Test step
        actions = {
            "player_0": env.action_space["player_0"].sample(),
            "player_1": env.action_space["player_1"].sample(),
        }
        obs, rewards, dones, info = env.step(actions)
        print("✅ RLlib wrapper step executed successfully")
        print(f"   Dones: {dones}")

        return True

    except Exception as e:
        print(f"❌ RLlib wrapper test failed: {e}")
        return False


def test_config_loading():
    """測試配置文件加載"""
    print("\nTesting config loading...")

    try:
        from train_mappo_ray import load_config

        # Test loading simple config
        config_path = "config/mappo_blotto_simple.yaml"
        if os.path.exists(config_path):
            config = load_config(config_path)
            print(f"✅ Config loaded successfully from {config_path}")
            print(f"   Environment config: {config.get('env_config', {})}")
            print(
                f"   Training iterations: {config.get('training', {}).get('training_iterations', 'N/A')}"
            )
        else:
            print(f"⚠️  Config file not found: {config_path}")
            return False

        return True

    except Exception as e:
        print(f"❌ Config loading test failed: {e}")
        return False


def test_ray_initialization():
    """測試 Ray 初始化"""
    print("\nTesting Ray initialization...")

    try:
        import ray

        # Initialize Ray with minimal resources
        if not ray.is_initialized():
            ray.init(num_cpus=2, num_gpus=0, ignore_reinit_error=True)

        print("✅ Ray initialized successfully")
        print(f"   Available resources: {ray.available_resources()}")

        # Test basic Ray functionality
        @ray.remote
        def test_function():
            return "Ray is working!"

        result = ray.get(test_function.remote())
        print(f"✅ Ray remote function test: {result}")

        # Shutdown Ray
        ray.shutdown()
        print("✅ Ray shutdown successfully")

        return True

    except Exception as e:
        print(f"❌ Ray initialization test failed: {e}")
        return False


def test_ppo_config_creation():
    """測試 PPO 配置創建"""
    print("\nTesting PPO config creation...")

    try:
        from train_mappo_ray import create_rllib_config, load_config

        # Load config and create RLlib config
        config_path = "config/mappo_blotto_simple.yaml"
        if os.path.exists(config_path):
            config = load_config(config_path)
            rllib_config = create_rllib_config(config)
            print("✅ PPO config created successfully")
            print("   Algorithm: PPO")
            print(f"   Framework: {rllib_config.framework_str}")
        else:
            print(f"⚠️  Config file not found: {config_path}")
            return False

        return True

    except Exception as e:
        print(f"❌ PPO config creation test failed: {e}")
        return False


def run_mini_training():
    """運行迷你訓練測試"""
    print("\nTesting mini training loop...")

    try:
        import ray
        from train_mappo_ray import create_rllib_config, load_config

        # Initialize Ray
        if not ray.is_initialized():
            ray.init(num_cpus=2, num_gpus=0, ignore_reinit_error=True)

        # Load config
        config_path = "config/mappo_blotto_simple.yaml"
        if not os.path.exists(config_path):
            print(f"⚠️  Config file not found: {config_path}")
            return False

        config = load_config(config_path)

        # Modify config for very quick test
        config["training"]["training_iterations"] = 2
        config["training"]["num_workers"] = 1
        config["training"]["train_batch_size"] = 200

        # Create and build algorithm
        rllib_config = create_rllib_config(config)
        algo = rllib_config.build()

        print("✅ Algorithm created successfully")

        # Run a few training iterations
        for i in range(2):
            result = algo.train()
            print(f"✅ Training iteration {i + 1} completed")
            print(f"   Episode reward mean: {result.get('episode_reward_mean', 0):.3f}")

        # Cleanup
        algo.stop()
        ray.shutdown()
        print("✅ Mini training test completed successfully")

        return True

    except Exception as e:
        print(f"❌ Mini training test failed: {e}")
        try:
            ray.shutdown()
        except:
            pass
        return False


def main():
    """運行所有測試"""
    print("=" * 60)
    print("Ray RLlib MAPPO Setup Test")
    print("=" * 60)

    tests = [
        ("Import Test", test_imports),
        ("Environment Test", test_environment),
        ("RLlib Wrapper Test", test_rllib_wrapper),
        ("Config Loading Test", test_config_loading),
        ("Ray Initialization Test", test_ray_initialization),
        ("PPO Config Creation Test", test_ppo_config_creation),
        ("Mini Training Test", run_mini_training),
    ]

    results = []

    for test_name, test_func in tests:
        print(f"\n{'=' * 20} {test_name} {'=' * 20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed = 0
    total = len(results)

    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:<25} {status}")
        if result:
            passed += 1

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! Your Ray RLlib MAPPO setup is ready!")
        print("\nNext steps:")
        print("1. Run basic training:")
        print(
            "   python src/rl/train_mappo_ray.py --config config/mappo_blotto_simple.yaml"
        )
        print("\n2. Monitor with TensorBoard:")
        print("   tensorboard --logdir ./logs/tensorboard_simple")
    else:
        print("\n⚠️  Some tests failed. Please check the error messages above.")
        print("Make sure you have installed all dependencies:")
        print("   pip install ray[rllib] torch pyyaml")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
