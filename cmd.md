Task1: all
python tests/test_config.py
python tests/test_logging.py

Task2: torch_py38
python -m unittest tests.test_graph_encoder -v

Task3: torch_py38
python tests/test_actor_critic.py

Task4: torch_py38
python tests/test_ppo_trainer.py
python tests/test_ppo_integration.py

Task5 torch_py38
python -m unittest tests.test_environment -v

Task6: base
python -m pytest tests/test_graph_generator.py -v
python -m pytest tests/test_curriculum_adaptive.py -v

python -m unittest tests.test_graph_generator -v

Task7: torch_py38
python -m pytest tests/test_graph_loader.py -v
python -m pytest tests/test_metrics.py -v
python -m pytest tests/test_baselines.py -v
python -m pytest tests/test_baselines.py -v

Task8: