from app.agents.utils import singleton, AGENT_REGISTRY


class TestSingletonDecorator:
    def test_two_calls_return_same_instance(self):
        @singleton
        class MyService:
            pass

        a = MyService()
        b = MyService()
        assert a is b

    def test_constructor_called_only_once(self):
        call_count = {"n": 0}

        @singleton
        class Counter:
            def __init__(self):
                call_count["n"] += 1

        Counter()
        Counter()
        Counter()

        assert call_count["n"] == 1

    def test_init_args_used_only_on_first_call(self):
        @singleton
        class Configured:
            def __init__(self, value=0):
                self.value = value

        obj1 = Configured(42)
        obj2 = Configured(99)   # ignored — singleton already exists

        assert obj1 is obj2
        assert obj1.value == 42

    def test_different_classes_have_independent_singletons(self):
        @singleton
        class Alpha:
            pass

        @singleton
        class Beta:
            pass

        assert Alpha() is not Beta()
        assert Alpha() is Alpha()
        assert Beta() is Beta()

    def test_singleton_preserves_class_attributes(self):
        @singleton
        class WithAttr:
            class_attr = "hello"

            def method(self):
                return self.class_attr

        obj = WithAttr()
        assert obj.method() == "hello"


class TestAgentRegistry:
    def test_general_conversation_registered(self):
        assert "general_conversation" in AGENT_REGISTRY

    def test_registry_entry_has_required_keys(self):
        for agent_id, info in AGENT_REGISTRY.items():
            assert "name" in info, f"{agent_id} missing 'name'"
            assert "description" in info, f"{agent_id} missing 'description'"
            assert "examples" in info, f"{agent_id} missing 'examples'"

    def test_examples_are_non_empty_list(self):
        for agent_id, info in AGENT_REGISTRY.items():
            assert isinstance(info["examples"], list), f"{agent_id} examples not a list"
            assert len(info["examples"]) > 0, f"{agent_id} examples list is empty"
