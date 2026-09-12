"""Tests for the multi-round adoption environment.

No LLM and no population file: the people are built in the test so the
neighbour relation and the round mechanics can be checked exactly.
"""

import pytest

from shachi.env.infoboard.adoption_env import (
    AdoptionEnv,
    AttributeParameters,
    ChoiceParameters,
    NeighbourParameters,
    NoParameters,
    ProductChoice,
    assign_budgets,
)
from shachi.env.infoboard.population import Person


def make_people(count: int, per_household: int = 2) -> list[Person]:
    """A line of households, one step apart, so distances are unambiguous."""
    people = []
    for index in range(count):
        household = index // per_household
        people.append(
            Person(
                person_id=f"p{index:03d}",
                household_id=f"h{household:03d}",
                latitude=float(household),
                longitude=0.0,
                age=30 + index,
                gender="男性" if index % 2 else "女性",
                family_type="夫婦のみ世帯",
                big_five={
                    "extraversion": 0.5,
                    "agreeableness": 0.5,
                    "conscientiousness": 0.5,
                    "neuroticism": 0.5,
                    "openness": 0.5,
                },
            )
        )
    return people


# --------------------------------------------------------------------------
# conditions
# --------------------------------------------------------------------------


def test_uniform_conditions_give_everyone_the_same_budget():
    assert assign_budgets("A", 5, seed=1) == [1] * 5
    assert assign_budgets("B", 5, seed=1) == [3] * 5
    assert assign_budgets("B_prime", 5, seed=1) == [5] * 5


def test_condition_c_matches_b_in_mean_but_not_in_spread():
    budgets = assign_budgets("C", 4000, seed=1)
    assert set(budgets) <= {1, 2, 3, 4, 5}
    # The whole point of B vs C is equal mean, different variance.
    assert abs(sum(budgets) / len(budgets) - 3.0) < 0.1
    assert len(set(budgets)) > 1


def test_condition_c_is_reproducible_from_the_seed():
    assert assign_budgets("C", 50, seed=7) == assign_budgets("C", 50, seed=7)
    assert assign_budgets("C", 50, seed=7) != assign_budgets("C", 50, seed=8)


def test_unknown_condition_is_rejected():
    with pytest.raises(ValueError):
        assign_budgets("D", 5, seed=1)


# --------------------------------------------------------------------------
# rounds
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_every_agent_is_asked_every_round():
    env = AdoptionEnv(people=make_people(6), condition="B", seed=1, num_rounds=3)
    assert env.num_agents() == 6

    observations = await env.reset()
    assert sorted(observations) == list(range(6))
    rounds = 0
    while not env.done():
        rounds += 1
        product = env.board.product_labels[0]
        observations = await env.step(
            {index: ProductChoice(product=product, reason="testing") for index in observations}
        )
    assert rounds == 3

    result = env.get_result()
    assert len(result.agent_rounds) == 6 * 3
    assert {record.round_number for record in result.agent_rounds} == {1, 2, 3}
    assert all(record.chosen_product == product for record in result.agent_rounds)


@pytest.mark.anyio
async def test_the_first_round_says_nobody_has_chosen_and_later_rounds_recall_the_choice():
    env = AdoptionEnv(people=make_people(2), condition="A", seed=1, num_rounds=2)
    observations = await env.reset()
    assert "first round" in observations[0].format_as_prompt_text()

    chosen = env.board.product_labels[1]
    observations = await env.step({index: ProductChoice(product=chosen, reason="r") for index in observations})
    assert f"You chose {chosen} last round" in observations[0].format_as_prompt_text()


@pytest.mark.anyio
async def test_an_agent_that_fails_to_answer_keeps_its_previous_choice():
    env = AdoptionEnv(people=make_people(2), condition="A", seed=1, num_rounds=2)
    await env.reset()
    chosen = env.board.product_labels[0]
    await env.step({0: ProductChoice(product=chosen, reason="r"), 1: ProductChoice(product=chosen, reason="r")})
    await env.step({0: None, 1: ProductChoice(product=chosen, reason="r")})

    result = env.get_result()
    second_round = [r for r in result.agent_rounds if r.round_number == 2 and r.agent_index == 0][0]
    assert second_round.chosen_product is None
    assert second_round.trace.answer_valid is False
    # The population state keeps the last valid adoption rather than emptying.
    assert env.choices[0] == chosen


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_four_tools_are_offered_and_tagged_by_information_source():
    env = AdoptionEnv(people=make_people(6), condition="B", seed=1, num_rounds=1)
    observations = await env.reset()
    assert sorted(tool.name for tool in observations[0].tools) == [
        "compare_on",
        "get_adoption_share",
        "get_neighbour_choice",
        "view_product",
    ]

    env._compare_on(0, AttributeParameters(attribute=env.board.attribute_keys[0]))
    env._neighbour_choice(0, NeighbourParameters(index=1))
    env._adoption_share(0, NoParameters())
    sources = [call.information_source for call in env._current[0].trace.tool_calls]
    assert sources == ["private", "local_social", "macro"]


@pytest.mark.anyio
async def test_a_neighbour_reports_what_they_chose_once_they_have_chosen():
    env = AdoptionEnv(people=make_people(4), condition="B", seed=1, num_rounds=2)
    await env.reset()
    assert "has not chosen yet" in env._neighbour_choice(0, NeighbourParameters(index=1)).format_as_prompt_text()

    chosen = env.board.product_labels[2]
    await env.step({index: ProductChoice(product=chosen, reason="because") for index in range(4)})
    reply = env._neighbour_choice(0, NeighbourParameters(index=1)).format_as_prompt_text()
    assert chosen in reply
    # The reason is deliberately withheld: in free-text mode the final answer is
    # the product name itself, so the only "reason" available was a restatement
    # of it. Producing a real explanation would require another LLM call and
    # change the interaction. Local social information is therefore limited to
    # what the neighbour adopted.
    assert "because" not in reply


@pytest.mark.anyio
async def test_the_closest_neighbour_is_a_housemate():
    people = make_people(6, per_household=2)
    env = AdoptionEnv(people=people, condition="B", seed=1, num_rounds=1)
    await env.reset()
    # Agent 0 shares a household with agent 1, so agent 1 is at distance zero.
    assert env.neighbours[0][0] == 1


@pytest.mark.anyio
async def test_out_of_range_neighbour_index_is_a_schema_error_not_a_crash():
    env = AdoptionEnv(people=make_people(4), condition="B", seed=1, num_rounds=1, num_neighbours=2)
    await env.reset()
    response = env._neighbour_choice(0, NeighbourParameters(index=9))
    assert response.error is not None
    assert env._current[0].trace.format_errors == 1


@pytest.mark.anyio
async def test_adoption_share_counts_the_population():
    env = AdoptionEnv(people=make_people(4), condition="B", seed=1, num_rounds=2)
    await env.reset()
    assert "nobody has chosen" in env._adoption_share(0, NoParameters()).format_as_prompt_text()

    chosen = env.board.product_labels[0]
    await env.step({index: ProductChoice(product=chosen, reason="r") for index in range(4)})
    lines = env._adoption_share(0, NoParameters()).format_as_prompt_text()
    assert f"{chosen}: 4" in lines


@pytest.mark.anyio
async def test_private_lookups_record_the_cells_they_revealed():
    env = AdoptionEnv(people=make_people(2), condition="B", seed=1, num_rounds=1)
    await env.reset()
    env._view_product(0, ChoiceParameters(product=env.board.product_labels[0]))
    env._compare_on(0, AttributeParameters(attribute=env.board.attribute_keys[0]))
    trace = env._current[0].trace
    assert trace.unique_cells == len(env.board.attribute_keys) + len(env.board.product_labels) - 1
    # Social lookups reveal no board cells, so they must not inflate that count.
    env._adoption_share(0, NoParameters())
    assert trace.unique_cells == len(env.board.attribute_keys) + len(env.board.product_labels) - 1


@pytest.mark.anyio
async def test_traces_are_fresh_each_round():
    env = AdoptionEnv(people=make_people(2), condition="B", seed=1, num_rounds=2)
    await env.reset()
    env._compare_on(0, AttributeParameters(attribute=env.board.attribute_keys[0]))
    assert env._current[0].trace.attempted_calls == 1

    await env.step({index: ProductChoice(product=env.board.product_labels[0], reason="r") for index in range(2)})
    assert env._current[0].trace.attempted_calls == 0
