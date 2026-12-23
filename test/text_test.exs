defmodule Tycho.TextTest do
  # What each row says (`text:`), when x holds the ids of its words.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.{Attribution, Slices, Text, Versus}
  alias Tycho.Kino, as: K

  setup :configure_livebook_bridge

  # A sentence of the words a to e: its score for class 1 is the mean of what each word is
  # worth (the padding, 0, nothing).
  @vocabulary %{"awful" => 1, "dull" => 2, "the" => 3, "good" => 4, "great" => 5}
  @worth [0.0, -2.0, -1.0, 0.0, 1.0, 2.0]

  defp model do
    Axon.input("words", shape: {nil, 4})
    |> Axon.embedding(6, 1)
    |> Axon.nx(&Nx.mean(&1, axes: [1]))
    |> Axon.dense(2, activation: :softmax)
  end

  # Class 1 gets twice the mean, class 0 the opposite: the log-odds are 4 times the mean.
  defp params do
    %{
      "embedding_0" => %{"kernel" => Nx.tensor(Enum.map(@worth, &[&1]))},
      "dense_0" => %{"kernel" => Nx.tensor([[-2.0, 2.0]]), "bias" => Nx.tensor([0.0, 0.0])}
    }
  end

  defp ids(texts) do
    for t <- texts do
      ids = t |> String.split() |> Enum.take(4) |> Enum.map(&@vocabulary[&1])
      ids ++ List.duplicate(0, 4 - length(ids))
    end
    |> Nx.tensor(type: :s32)
  end

  describe "the text of each row" do
    test "one entry per row, or a function of the row" do
      x = ids(["the great", "dull", "good good"])
      rows = &Text.rows!(&1, x[[0..2//2]], [0, 2], 3, "f/1")

      assert rows.(nil) == nil
      assert rows.(["the great", nil, ["good", "good"]]) == ["the great", ["good", "good"]]
      assert rows.(fn ids -> "#{hd(ids)} first" end) == ["3 first", "4 first"]

      assert_raise ArgumentError, ~r/f\/1: text: has 1 entries, one per row of x is 3/, fn ->
        rows.(["one"])
      end

      for bad <- ["one", [1, 2, 3], [[1], [2], [3]], fn _ -> 1 end] do
        assert_raise ArgumentError, ~r/text: expects what each row of x says/, fn ->
          rows.(bad)
        end
      end
    end

    test "words, pieces of words and sentences" do
      assert Text.words("It's NOT good, is it?") == ["it's", "not", "good", "is", "it", "?"]
      assert Text.count(Text.words("It's NOT good, is it?")) == 5
      assert Text.words("ação não") == ["ação", "não"]
      assert Text.words("好きです a") == ["好", "き", "で", "す", "a"]
      assert Text.words(["New York", ",", "?"]) == ["new york", "?"]

      assert Text.sentence(["un", "##believ", "##able", "!"]) == "unbelievable !"
      assert Text.sentence(["Ġa", "Ġfin", "ely"]) == "a finely"
      assert Text.sentence(["▁a", "▁fin", "ely"]) == "a finely"
      assert Text.words(["un", "##believ", "##able"]) == ["unbelievable"]
      assert Text.sentence("  two\n lines ") == "two lines"

      assert Text.clip("a sentence", 20) == "a sentence"
      assert Text.clip("a long sentence", 9) == "a long…"
      assert Text.clip("unbelievable", 5) == "unbe…"
    end

    test "the words go with the ids, or nothing is said of them" do
      assert Text.align("a b", [5, 6, 0, 0]) == {["a", "b", nil, nil], []}
      assert Text.align("a b", [0, 0, 5, 6]) == {[nil, nil, "a", "b"], []}
      assert Text.align("a b c d", [5, 6, 7, 8]) == {["a", "b", "c", "d"], []}
      assert Text.align("a b c d e", [5, 6, 7, 8]) == {["a", "b", "c", "d"], ["e"]}
      # Padded with another id than 0, and 0 the id of a word, as RoBERTa does.
      assert Text.align(["<s>", "a"], [0, 9, 1, 1], 1) == {["<s>", "a", nil, nil], []}
      assert Text.align(["<s>", "a", "b"], [0, 9, 8, 1], 1) == {["<s>", "a", "b", nil], []}
      assert Text.align("a b c", [0, 5, 6, 7]) == {[nil, "a", "b", "c"], []}

      # A tokenizer that cut more, or fewer, than the spaces do.
      assert Text.align("a b", [5, 6, 7, 0]) == nil
      assert Text.align("a b c", [5, 6, 0, 0]) == nil
      assert Text.align("a b c", [0, 0, 5, 6]) == nil
      assert Text.align("a b c d", [5, 6, 7, 0]) == nil
      assert Text.align("a b c d e", [5, 6, 7, 0]) == nil
      assert Text.align("", [0, 0]) == nil
    end

    test "the id of the padding is the one that fills the short rows" do
      assert Text.padding(["a b", "a b c"], [[0, 9, 1, 1], [0, 9, 8, 1]]) == 1
      assert Text.padding(["a", "a b"], [[3, 3, 3, 9], [3, 3, 5, 6]]) == 3
      assert Text.padding(["a b c"], [[7, 8, 9, 1]]) == 0
      assert Text.padding([], []) == 0
    end
  end

  describe "taking each word out" do
    test "its weight is how much the log-odds of the class move, 0 for the padding" do
      x = ids(["the great dull"])
      r = Attribution.explainer(model()).(params(), x, class: 1)

      assert r.method == :occlusion and r.check == nil
      # The mean of 0, 2, -1 and 0 is 0.25; without "great" it is -0.25, without "dull" 0.5.
      assert_in_delta r.score, 1.0, 1.0e-5
      assert_in_delta r.baseline_score, 0.0, 1.0e-5
      expected = [0.0, 2.0, -1.0, 0.0]

      for {a, b} <- Enum.zip(Nx.to_list(r.attribution), expected),
          do: assert_in_delta(a, b, 1.0e-5)

      p = fn z -> 1 / (1 + :math.exp(-z)) end

      for {a, b} <- Enum.zip(Nx.to_list(r.without), Enum.map([1.0, -1.0, 2.0, 1.0], p)),
          do: assert_in_delta(a, b, 1.0e-5)

      # The other class sees the opposite, and the predicted one is the default.
      other = Attribution.explainer(model()).(params(), x, class: 0)
      assert Nx.all_close(Nx.negate(other.attribution), r.attribution) |> Nx.to_number() == 1
      assert Attribution.explainer(model()).(params(), x, []).class == 1

      # Another id in its place, as that of an unknown word.
      unknown = Attribution.explainer(model()).(params(), x, class: 1, baseline: 2)
      assert_in_delta Nx.to_number(unknown.attribution[1]), 3.0, 1.0e-5
      assert Nx.to_number(unknown.attribution[2]) == 0.0

      as_p = Attribution.explainer(model(), output: :probabilities).(params(), x, class: 1)
      assert_in_delta Nx.to_number(as_p.attribution[1]), p.(1.0) - p.(-1.0), 1.0e-5
      assert_in_delta as_p.score, p.(1.0), 1.0e-5
    end

    test "a function, of the rows or not, gives the same; gradients are refused" do
      x = ids(["the great dull"])
      r = Attribution.explainer(model()).(params(), x, class: 1)

      for {fun, opts} <- [
            {fn p, x -> Axon.predict(model(), p, x) end, []},
            {fn p, x, _rows -> Axon.predict(model(), p, x) end, [row: 7]}
          ] do
        same = Attribution.explainer(fun).(params(), x, [class: 1, method: :occlusion] ++ opts)
        assert Nx.all_close(same.attribution, r.attribution, atol: 1.0e-4) |> Nx.to_number() == 1
        assert Nx.all_close(same.without, r.without, atol: 1.0e-4) |> Nx.to_number() == 1
      end

      assert_raise ArgumentError, ~r/x holds ids.*no :gradient/, fn ->
        Attribution.explainer(model()).(params(), x, method: :gradient)
      end
    end

    test "works on numbers too, and on an answer that is not allowed" do
      linear = fn %{w: w}, x -> Nx.dot(x, w) end
      x = Nx.tensor([[1.0, 2.0, 3.0]])
      w = %{w: Nx.tensor([[1.0], [0.0], [-2.0]])}

      r =
        Attribution.explainer(linear).(w, x,
          class: 1,
          method: :occlusion,
          baseline: Nx.tensor([0.0, 0.0, 1.0])
        )

      assert Nx.to_list(r.attribution) == [1.0, 0.0, -4.0]

      masked = fn _, x ->
        Nx.concatenate([x, Nx.broadcast(:neg_infinity, {Nx.axis_size(x, 0), 1})], axis: 1)
      end

      r = Attribution.explainer(masked).(%{}, x, class: 2, method: :occlusion)
      # Against the best of the others: without it, 2.
      assert_in_delta r.score, 3 - :math.log(:math.exp(1) + :math.exp(2)), 1.0e-5
      # The one not allowed keeps a probability of 0, whatever is taken out.
      r = Attribution.explainer(masked).(%{}, x, class: 3, method: :occlusion)
      assert Nx.to_list(r.without) == [0.0, 0.0, 0.0]
      assert Enum.all?(Nx.to_list(r.attribution), &is_float/1)
    end

    test "a model that also takes the mask of the words, and has no answer without any" do
      ids = Axon.input("input_ids", shape: {nil, 4})
      mask = Axon.input("attention_mask", shape: {nil, 4})

      pool = fn words, mask, _opts ->
        mask = Nx.new_axis(mask, 2)
        words |> Nx.multiply(mask) |> Nx.sum(axes: [1]) |> Nx.divide(Nx.sum(mask, axes: [1]))
      end

      masked =
        [Axon.embedding(ids, 6, 1), mask]
        |> then(&Axon.layer(pool, &1, op_name: :pool))
        |> Axon.dense(2, activation: :softmax)

      fun = fn p, x ->
        Axon.predict(masked, p, %{"input_ids" => x, "attention_mask" => Nx.not_equal(x, 0)})
      end

      explain = Attribution.explainer(fun)

      # The mean of 2 and -1 is 0.5, of one alone, itself.
      r = explain.(params(), ids(["great dull"]), class: 1, method: :occlusion)

      for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [6.0, -6.0, 0.0, 0.0]),
          do: assert_in_delta(a, b, 1.0e-3)

      r = explain.(params(), ids(["great"]), class: 1, method: :occlusion)
      assert Nx.to_list(r.attribution) == [0.0, 0.0, 0.0, 0.0] and r.baseline_score == nil
      assert hd(Nx.to_list(r.without)) == :nan and Nx.to_number(r.without[1]) > 0.99

      widget = K.Attribution.new(fun, ids(["great"]), text: ["great"], id: :text_m)
      connect(widget)
      Tycho.emit(%{}, %{type: :start, params: params()})
      assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)
      push_event(widget, "explain", %{"example" => 0, "key" => 0, "class" => 1})

      assert_receive {:event, "explained", %{without: [nil, _, _, _], values: [+0.0 | _]}, _},
                     5000

      Tycho.stop(:text_m)
    end

    test "many words take several batches" do
      w = Nx.iota({200}, type: :f32)
      sum = fn %{w: w}, x -> Nx.dot(x, w) |> Nx.new_axis(1) end
      x = Nx.broadcast(1, {1, 200})
      r = Attribution.explainer(sum).(%{w: w}, x, class: 1, method: :occlusion)
      assert Nx.all_close(r.attribution, w, rtol: 1.0e-3) |> Nx.to_number() == 1
    end
  end

  describe "slices of texts" do
    # 400 sentences: 2 to 9 words of which every fifth has "not", and those are wrong.
    defp sentences do
      for i <- 0..399 do
        words =
          for j <- 0..rem(div(i, 5), 8), do: Enum.at(~w(this film is so very long), rem(i + j, 6))

        Enum.join(["well" | words] ++ if(rem(i, 5) == 0, do: ["not"], else: []), " ")
      end
    end

    test "finds the word the errors go with, and shows its sentences" do
      text = sentences()
      x = Nx.remainder(Nx.iota({400, 9}), 997)
      wrong = for i <- 0..399, do: if(rem(i, 5) == 0 and rem(i, 25) != 0, do: 1, else: 0)
      r = Slices.from_errors(wrong, x, text: text)

      assert [%{text: "the text has “not”", count: 80, error: 0.8} = s | _] = r.found
      assert [%{row: 5, text: first, error: 1.0} | _] = s.examples
      assert length(s.examples) == 5 and first == Enum.at(text, 5)
      concentrated = Enum.find(r.findings, &(&1.id == "concentrated"))
      assert concentrated.title == "The errors concentrate where the text has “not”"
      assert concentrated.detail =~ ~r/Row 5, for one: “well .*not”\.$/

      # The lengths are measured without asking.
      assert [%{name: "length", labels: labels}] = r.groupings
      assert hd(labels) =~ ~r/^texts of fewer than \d words$/
      assert List.last(labels) =~ ~r/^texts of \d+ words or more$/

      # Without the text there is nothing to search in a table of ids.
      assert Slices.from_errors(wrong, x).found == []
      # A range of an id is no slice, unless asked.
      refute Enum.any?(r.found, &(&1.text =~ "feature"))
    end

    test "by a word, by any of several and by length" do
      text = sentences()
      y = for i <- 0..399, do: rem(i, 2)
      right = for c <- y, do: if(c == 1, do: [0.1, 0.9], else: [0.9, 0.1])
      x = Nx.broadcast(0, {400, 2})

      r =
        Slices.find(Nx.tensor(right), y, x,
          text: text,
          by: [{:word, "NOT"}, {:word, ["not", "long", "so"]}, :length]
        )

      [one, any, length] = r.groupings
      assert one.labels == ["texts with “NOT”", "texts without “NOT”"] and one.counts == [80, 320]
      assert hd(any.labels) == "texts with “not”, “long” or “so”"
      assert Enum.sum(length.counts) == 400

      conditions = for g <- [one, any], l <- g.labels, do: l
      assert length(conditions) == 4
      var = %{var: {:word, "not"}, name: "x"}
      assert Slices.condition_text(var, "texts without “not”") == "the text has no “not”"

      for by <- [:length, {:word, "not"}] do
        assert_raise ArgumentError, ~r/give text:/, fn ->
          Slices.find(Nx.tensor(right), y, x, by: by)
        end
      end

      assert_raise ArgumentError, ~r/takes a word or a list/, fn ->
        Slices.find(Nx.tensor(right), y, x, text: text, by: [{:word, :not}])
      end
    end

    test "nothing is found in errors of pure chance" do
      text = sentences()
      x = Nx.broadcast(0, {400, 1})
      :rand.seed(:exsss, {7, 8, 9})

      found =
        for _ <- 1..20 do
          errors = for _ <- 1..400, do: if(:rand.uniform() < 0.2, do: 1.0, else: 0.0)
          length(Slices.from_errors(errors, x, text: text).found)
        end

      assert Enum.count(found, &(&1 > 0)) <= 1
    end

    test "two models on texts: where, and which sentences" do
      text = sentences()
      a = List.duplicate(0.0, 400)
      b = for i <- 0..399, do: if(rem(i, 5) == 0, do: 1.0, else: 0.0)
      v = Versus.compare([a: a, b: b], text: text)
      assert Enum.any?(v.found, &(&1.text =~ "“not”"))
      assert hd(v.examples["a"]).text =~ "not"
      refute Map.has_key?(hd(Versus.compare(a: a, b: b).examples["a"]), :text)

      data = connect(K.Versus.new(v))
      assert hd(hd(data.examples)).text =~ "not"

      assert_raise ArgumentError, ~r/functions of a row need x:/, fn ->
        Versus.compare([a: a, b: b], text: fn _ -> "a" end)
      end
    end
  end

  describe "the data" do
    test "texts that became the same ids are not copies of each other" do
      x = Nx.tensor([[1, 1, 900], [1, 1, 900], [1, 1, 900], [5, 6, 7], [5, 6, 7], [8, 9, 1]])
      y = Nx.tensor([0, 1, 0, 1, 1, 0])
      text = ["a spy thriller", "a dull snoozer", "A spy thriller.", "see it", "see it", "no"]
      find = fn r, id -> Enum.find(r.findings, &(&1.id == id)) end

      plain = Tycho.Data.check(x, y, tokens: true)
      assert plain.duplicates.rows == 3 and plain.duplicates.merged == nil
      assert find.(plain, "conflicting").hint =~ "different texts that became the same ids"

      r = Tycho.Data.check(x, y, tokens: true, text: text)
      assert r.duplicates.rows == 2 and r.duplicates.conflicting == 0
      assert %{rows: 3, groups: 1, conflicting: 1, examples: [[0, 1]]} = r.duplicates.merged
      assert find.(r, "conflicting") == nil
      merged = find.(r, "merged")
      assert merged.detail =~ "“a spy thriller” (row 0) and “a dull snoozer” (row 1), for one."
      assert merged.detail =~ "One group of them does not even agree on the label."

      # A test row is a copy when it says the same.
      test = {Nx.tensor([[1, 1, 900], [5, 6, 7]]), Nx.tensor([0, 1])}
      opts = [tokens: true, test: test]
      assert Tycho.Data.check(x, y, opts).leakage.pairs == [[0, 2], [1, 4]]
      assert Tycho.Data.check(x, y, [text: text] ++ opts).leakage.rows == 2
      opts = [text: text, test_text: ["a new one", "see it"]] ++ opts
      assert Tycho.Data.check(x, y, opts).leakage.pairs == [[1, 4]]

      widget = K.Data.new(x, y, opts)
      connect(widget)
      assert_broadcast_event(widget, "report", data, 5000)

      assert Enum.at(data.train.texts, Enum.find_index(data.train.rows, &(&1 == 1))) ==
               "a dull snoozer"

      assert data.test.texts == ["see it"]

      assert_raise ArgumentError, ~r/there is no test set/, fn ->
        Tycho.Data.check(x, y, test_text: text)
      end

      assert_raise ArgumentError, ~r/has 1 entries, one per row of x is 6/, fn ->
        Tycho.Data.check(x, y, text: ["a"])
      end
    end
  end

  describe "the widgets" do
    setup do
      text = ["the great", "dull dull the", "good the good the great", "awful", "the good"]
      {:ok, x: ids(text), y: Nx.tensor([1, 0, 1, 0, 1]), text: text}
    end

    test "each one sends the sentence of the rows it shows", %{x: x, y: y, text: text} do
      o = [text: text, id: :text_w]
      m = model()

      assert connect(K.Confusion.new(m, x, y, o ++ [samples: 3])).opts.texts ==
               for(i <- [0, 2, 4], do: Enum.at(text, i))

      assert connect(K.Examples.new(m, x, y, o)).texts == text
      assert connect(K.Embeddings.new(m, x, y, o)).texts == text
      assert connect(K.Embeddings.new(m, x, y, id: :text_w)).texts == nil

      r = connect(K.Regression.new(m, x, Nx.as_type(y, :f32), o ++ [output: 0]))
      assert r.texts == text and r.features == ["words"] and r.inputs == [[2, 3, 5, 1, 2]]
      Tycho.stop(:text_w)
    end

    test "the examples of events are looked up in the list", %{text: text} do
      widget = K.Examples.new(text: text, id: :text_ev)
      assert connect(widget).texts == nil
      probs = Nx.tensor([[0.2, 0.8], [0.6, 0.4]])
      Tycho.Examples.emit(probs, Nx.tensor([1, 0]), epoch: 0, index: [2, 9])
      assert_broadcast_event(widget, "examples", %{texts: ["good the good the great", ""]}, 2000)
      Tycho.stop(:text_ev)

      assert_raise ArgumentError, ~r/must be a list here/, fn ->
        K.Examples.new(text: fn _ -> "a" end)
      end
    end

    test "Attribution: the words, one method, and what is left without each", ctx do
      %{x: x, y: y, text: text} = ctx
      widget = K.Attribution.new(model(), x, y: y, text: text, examples: 2, id: :text_a)
      data = connect(widget)
      assert data.methods == ["occlusion"] and data.ids and data.baseline == "0, the padding"
      assert data.indices == [0, 4]

      assert hd(data.texts) == %{
               sentence: "the great",
               tokens: ["the", "great", nil, nil],
               left: []
             }

      Tycho.emit(%{}, %{type: :start, params: params()})
      assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)
      push_event(widget, "explain", %{"example" => 0, "key" => 0, "class" => 1})

      assert_receive {:event, "explained",
                      %{method: "occlusion", values: values, without: without}, _},
                     5000

      assert_in_delta Enum.at(values, 1), 2.0, 1.0e-4
      assert_in_delta Enum.at(without, 1), 0.5, 1.0e-4

      # One picked elsewhere comes with its text, the end of which was cut.
      send(widget.pid, {:tycho_select, 2})
      assert_broadcast_event(widget, "select", %{row: 2, added: %{text: added}}, 2000)
      assert added.left == ["great"] and length(added.tokens) == 4

      # Short rows filled with 5: that is what takes the place of a word, unless told.
      filled = Nx.tensor([[3, 4, 5, 5], [2, 2, 3, 5]])
      of = fn o -> connect(K.Attribution.new(model(), filled, [id: :text_a] ++ o)) end
      data = of.(text: ["the good", "dull dull the"])
      assert data.baseline == "5, the padding"
      assert List.last(data.texts).tokens == ["dull", "dull", "the", nil]
      assert of.([]).baseline == "0, the padding"
      assert of.(baseline: 2).baseline == "the id 2"
      assert of.(text: ["the good", "dull dull the"], baseline: :zeros).baseline == "the id 0"

      # Cut by another tokenizer: the sentence, and no word for the ids.
      other = K.Attribution.new(model(), x, text: Enum.map(text, &(&1 <> " .")), id: :text_a)
      assert hd(connect(other).texts).tokens == nil

      # Of a function given ids and a text; and a table keeps the gradients.
      fun = fn p, x -> Axon.predict(model(), p, x) end
      assert connect(K.Attribution.new(fun, x, text: text, id: :text_a)).methods == ["occlusion"]
      table = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
      table = connect(K.Attribution.new(table, Nx.iota({3, 2}, type: :f32), id: :text_a))
      assert hd(table.methods) == "integrated" and "occlusion" in table.methods
      assert table.texts == nil
      Tycho.stop(:text_a)
    end

    test "Slices searches the words, with sentences in what it finds" do
      text = for i <- 0..199, do: if(rem(i, 4) == 0, do: "the great", else: "the good good")
      y = for i <- 0..199, do: if(rem(i, 4) == 0, do: 0, else: 1)
      widget = K.Slices.new(model(), ids(text), y, text: text, id: :text_s)
      data = connect(widget)
      assert data.searched and Enum.map(data.groupings, & &1.name) == ["class", "length"]
      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params()})
      assert_broadcast_event(widget, "update", %{found: [found | _]}, 5000)
      assert found.error == 1.0 and hd(found.examples).text == "the great"
      Tycho.stop(:text_s)
    end
  end
end
