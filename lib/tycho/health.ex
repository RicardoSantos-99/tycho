defmodule Tycho.Health do
  @moduledoc """
  Watches training events and points out the usual problems, with when they started and
  what to try. `Tycho.Kino.Health` shows them in Livebook; this module is the logic,
  usable anywhere (`new/1`, `observe/3`, `alerts/1`).

  | id            | level    | when                                                          |
  | ------------- | -------- | ------------------------------------------------------------- |
  | `nan`         | critical | the loss is NaN or infinite                                   |
  | `nan_weights` | critical | some parameter is NaN or infinite                             |
  | `diverging`   | critical | the last losses are more than 5× its starting value, or one is 100× that of the first batch and the next is still above it (in a training that sends only epochs, those of the last two, or one, against the first) |
  | `exploding`   | critical | a layer's gradient norm is huge for this loss, or 100× the largest it had at first |
  | `last_step_only` | critical | a recurrent layer learns from the last step of the sequence alone: Nx before 1.0 gets its gradient wrong, unless it has `unroll: :static` (with the `:model` of `Tycho.Axon.attach/2`) |
  | `other_loss` | critical | the step of the training computes another loss than the one it was given: Axon (up to 0.9) forgets the `sparse: true` of `categorical_cross_entropy` when the model ends in a softmax (with the `:model`, the `:loss` and rows to try them on) |
  | `always_one`  | critical | the model has one output, and it is exactly 1 for every row: a softmax over a single output |
  | `stuck_averages` | critical | a batch norm learns and its averages (`"mean"`, `"var"`) are still those it started with: Axon loses them in a model with a connection that skips layers, and the model answers wrong outside training |
  | `spikes`      | warning  | the loss jumps far above its recent values, again and again (3 times in 500 readings) |
  | `noisy`       | warning  | the loss bounces a lot over 60 readings and is not going down, in them or since the last epoch (and is not yet near 0); `info` once less than half of it is left |
  | `overfitting` | warning  | 3+ epochs after its best, the validation loss is over 2% worse while that of training went on falling (2% under its lowest up to then), and by more than the choice of the rows explains |
  | `apart`       | warning  | the validation loss is over 1.5 times that of training in each of the first three epochs: other data, or a model that answers otherwise in evaluation |
  | `validation_up` | info   | the same, but with so few validation rows that their choice may explain it |
  | `dead`        | warning  | half or more of a ReLU layer outputs zero for every input (20 rows of them at least) |
  | `big_updates` | warning  | an epoch changed a layer's weights by more than 50%, and the loss did not fall |
  | `one_class`   | warning  | the validation answers are hardly better than always saying the most common class: nearly as many wrong, and not half as many again right (needs the share of it, which `Tycho.Axon.attach/2` sends with `:validation`) |
  | `vanishing`   | warning  | a layer's gradient norm is practically zero, or 10⁴× below the largest (not one frozen on purpose); `info` with nearly all of the loss gone |
  | `nan_metric`  | warning  | the validation loss is NaN or infinite and that of training is not; `info` for any other metric |
  | `no_loss`     | info     | no measurement has the name of the loss and another looks like one: it is not being checked (see `:loss`) |
  | `unread_loss` | warning  | the training loss can no longer be read from the mean Axon keeps of it, and what is known is that it is below a limit (`meta.unread`): after a batch with a loss a million times that of the others, or tens of millions of steps |
  | `alike`       | warning  | what the model generates (`Tycho.Samples`) is the same whatever it is given, three times in a row, or twice once it had not been |
  | `plateau`     | info     | the training loss improved less than 0.5% in 5 epochs, or went up (and is not yet near 0); `warning` when after 6 epochs or more it is still where it started, or hardly below its first epoch |
  | `frozen`      | info     | a layer's weights stopped changing for 3 epochs (not one frozen on purpose) |
  | `some_dead`   | info     | a quarter or more of a ReLU layer does (`:dead` moves both)   |

  ## Losses that go below zero

  "5× its starting value" says nothing of a loss with no floor at 0, such as the
  log-likelihood of a density or minus a similarity: it can start at 0.1 and go down to -3.
  Once a loss has been negative, every rule above that compares two of its values does it
  with how far it has come since the start.

  ## What the events can carry

  Keys of `meta`, which `Tycho.Axon.attach/2` sends (`Tycho.emit/2` from a loop of your
  own can too, `Tycho.Loop` sends the last one, and the Python package all of them), make the
  alerts surer:

    * `:first_loss` (step events): the loss of the first batch, before any update. The first
      reading is the mean of many steps, and a learning rate far too high has already blown
      the loss up by then: without it, that is where the training seems to have started;
    * `:unread`: what could not be measured, with the limit it is below, `%{"loss" => 13.0}`
      (see `Tycho.Axon`);
    * `:frozen` (epoch events): the names of the layers that are frozen on purpose;
    * `:validation_parts` (epoch events): the validation loss of ten parts of its rows, always
      the same ones. A validation set is a sample, and with a few hundred rows another one
      would put the best epoch elsewhere: the rise since then counts as overfitting when it is
      two standard errors of what it is in each part. `[]` says that the rows are too few to
      tell: no rise counts. Without this key, any rise of 2% does.

  ## Alerts that come and go

  Alerts stay listed after the condition goes away, marked as no longer active, so a
  problem that happened and passed is not lost. An alert is what the numbers look like, and a
  healthy training can look bad for a while: one that stays counts more than one that shows up
  and goes.
  """

  @window 60
  # Loss spikes are counted over this many readings: in 15,000 of a healthy training with
  # batches of 4, some always jump.
  @span 500
  @levels %{"critical" => 0, "warning" => 1, "info" => 2}
  @little_left "Nearly all of the loss the training started with is gone, and with little left to correct the gradient gets small in a healthy network too. If the validation is fine there is nothing to fix, and more epochs will change little."

  @ids ~w(nan nan_weights diverging exploding last_step_only other_loss always_one stuck_averages spikes noisy
          overfitting validation_up dead big_updates one_class vanishing nan_metric no_loss plateau frozen
          some_dead alike apart unread_loss)
  # Fewer rows than this say little of a neuron that fires now and then.
  @few 20

  @doc """
  A new state. Options:
    * `:loss`: name of the loss measurement (default `"loss"`). Networks trained against each
      other, as in a GAN, have a loss each that rises when the other gets better: do not
      name one of them here, as a healthy training would look stuck or diverging;
    * `:model` and `:inputs`: an Axon model (or a topology) and what it takes, a tensor with a
      row per example or, with several inputs, the map Axon takes, to check on every epoch the
      layers with a ReLU right after them, or after their normalization. The units of a
      convolution are its channels: one is dead when it is zero all over every image. All the
      rows are used, and of a large network as many as give 100 million values (100 at least).
      The alert says how many: on few, a neuron that rarely fires looks dead, and under 20
      rows it is never more than a note;
    * `:dead`: the share of a layer that must be dead for the `dead` warning (default
      0.5). From half of that share, a lighter `some_dead` note;
    * `:group`: how alerts name many layers: `:auto` (default: by block beyond 16
      layers), `false` or a function, as in `Tycho.Blocks.group/3`.
  """
  def new(opts \\ []) do
    Tycho.Args.options!(opts, ~w(loss model inputs dead group)a, "Tycho.Health.new/1")

    dead = Keyword.get(opts, :dead, 0.5)

    unless is_number(dead) and dead > 0 and dead <= 1,
      do:
        raise(
          ArgumentError,
          "dead: must be a share of a layer's neurons, above 0 and up to 1, got: #{inspect(dead)}"
        )

    %{
      loss: to_string(opts[:loss] || "loss"),
      dead: dead,
      group: Keyword.get(opts, :group, :auto),
      # The layers with a ReLU, `fn params, x -> one summary each end`, and the rows.
      relus: nil,
      watched?: opts[:model] != nil and opts[:inputs] != nil,
      samples: nil,
      rows: nil,
      window: [],
      first: [],
      start: nil,
      # The epoch it goes on from, when nothing of what came before it was seen: what is said
      # of the start is not of this.
      from: nil,
      blown: nil,
      # The loss had gone well below its start before it was found diverging.
      fell: false,
      lowest: nil,
      # The largest reading and where it was, and the events (steps, epochs) that say of the
      # loss only the limit it is below.
      highest: nil,
      unread: %{},
      readings: 0,
      nan_metrics: [],
      survived: nil,
      # Where the first NaN was born, when the training says it (from Python).
      first_nan: nil,
      # The gradient was NaN while the loss was a number: the loss does not say it is over.
      gradient?: false,
      # How many times in a row the samples were all alike, and whether they ever were not.
      alike: 0,
      varied: false,
      loss?: false,
      calm: [],
      high: 0,
      spikes: [],
      epochs: [],
      parts: %{},
      # That of the training, of whose functions the hints speak.
      language: nil,
      accuracy: %{},
      grad_first: %{},
      previous: %{},
      previous_at: nil,
      still: %{},
      alerts: %{},
      checks: 0
    }
    |> watch(opts[:model], opts[:inputs])
  end

  defp watch(state, model, inputs) when model == nil or inputs == nil, do: state

  defp watch(state, model, inputs) do
    case Tycho.Topology.try_from(model) do
      {:ok, topology} ->
        x = inputs!(topology, inputs)
        measure = &Tycho.Activations.summarize(topology, &1, &2)
        %{state | relus: {topology.layers, measure}, samples: x, rows: Nx.axis_size(x, 0)}

      :error when is_struct(model) ->
        x = Tycho.Inputs.inputs!(inputs, model, "inputs:")
        Tycho.Predict.check_input!(model, x)

        case Tycho.Activations.graph(model, x, ~w(relu relu6)) do
          {_none, nil} ->
            state

          {layers, _} = relus ->
            rows = Tycho.Inputs.rows(x)
            {x, [], _} = Tycho.Inputs.sample(x, [], Tycho.Activations.enough(layers, rows))
            %{state | relus: relus, samples: x, rows: rows}
        end

      # A function, or a recording: they have no layers to compute.
      :error ->
        state
    end
  end

  defp inputs!(topology, inputs) do
    x =
      case inputs do
        %{} = one when not is_struct(one) and map_size(one) == 1 -> one |> Map.values() |> hd()
        _ -> Tycho.Args.tensor!(inputs, "inputs:")
      end

    width = if Nx.rank(x) >= 2, do: div(Nx.size(x), Nx.axis_size(x, 0))
    takes = topology.input.units

    if width != takes,
      do:
        raise(
          ArgumentError,
          "inputs: the model takes rows of #{takes} values, got a tensor of shape #{inspect(Nx.shape(x))}"
        )

    x
  end

  @doc false
  # The ids of the alerts, for who is asked to act on one of them.
  def ids, do: @ids

  @doc "Updates the state with one event."
  def observe(state, measurements, meta) do
    state = %{state | checks: state.checks + 1, language: meta[:language]}

    case meta do
      %{type: :step} -> step(state, measurements, meta, where(meta))
      %{type: :epoch} -> epoch(state, measurements, meta, where(meta))
      %{type: :samples} -> samples(state, Tycho.Samples.variety(meta), made(meta))
      _ -> state
    end
  end

  @doc false
  # `state` for a training that starts from where another stopped (`meta` of its `:start`), which
  # is the one it has seen, or one that nothing was seen of. Going on from its end, all goes on.
  # From an earlier epoch, the alerts are of weights that are gone, and what was read until that
  # epoch stays.
  def goes_on(state, meta) do
    from = meta[:epoch]
    kept = Enum.filter(state.epochs, fn {e, _, _} -> is_integer(e) and e < from end)
    until = &Map.filter(&1, fn {e, _} -> is_integer(e) and e < from end)

    cond do
      state.checks == 0 ->
        %{state | from: from}

      kept == state.epochs and not match?(%{active: true}, state.alerts["nan"]) ->
        state

      true ->
        losses = for {_, t, v} <- kept, l <- [t, v], is_number(l), do: l

        %{
          state
          | from: if(kept == [], do: from, else: state.from),
            start: if(kept == [], do: nil, else: state.start),
            first: if(kept == [], do: [], else: state.first),
            epochs: kept,
            parts: until.(state.parts),
            accuracy: until.(state.accuracy),
            lowest: Enum.min(losses, fn -> nil end),
            window: [],
            calm: [],
            spikes: [],
            high: 0,
            blown: nil,
            fell: false,
            highest: nil,
            unread: %{},
            nan_metrics: [],
            survived: nil,
            first_nan: nil,
            gradient?: false,
            alike: 0,
            previous: %{},
            previous_at: nil,
            still: %{},
            alerts: %{}
        }
    end
  end

  @doc """
  The alerts, most severe and then oldest first. One that went away stays in the list with
  `active: false`; if it comes back, its `:since` and `:count` are those of this time.
  """
  def alerts(state) do
    state.alerts
    |> Map.values()
    |> Enum.sort_by(&{not &1.active, @levels[&1.level], &1.order})
  end

  @doc false
  # What nothing sent so far lets it see, in words: "no problems" is not said of it.
  def not_looked(%{epochs: []}), do: []

  def not_looked(state) do
    [
      if(not Enum.any?(state.epochs, fn {_, _, v} -> v != nil end),
        do: "overfitting (no validation loss came)"
      ),
      if(state.grad_first == %{},
        do: "gradients that explode or vanish (no gradients came)"
      ),
      if(not state.watched?, do: "dead neurons (they take model: and inputs:)")
    ]
    |> Enum.reject(&is_nil/1)
  end

  defp where(%{type: :step} = m),
    do:
      if(m[:step], do: "step #{m[:step]}", else: "a step") <>
        if(m[:epoch], do: " (epoch #{m[:epoch] + 1})", else: "")

  defp where(%{epoch: e}) when e != nil, do: "epoch #{e + 1}"
  defp where(_), do: "an epoch"

  # (Samples can be made before the first epoch, or several times in one.)
  defp made(%{step: s} = meta) when is_integer(s) and s > 0, do: where(%{meta | type: :step})
  defp made(%{epoch: e} = meta) when e != nil, do: where(meta)
  defp made(_), do: "the start"

  ## Samples

  # A few that are alike are the prompts' or chance, and all of them at the first epochs, before
  # a network has learned to tell its inputs apart. Three times in a row, or twice once they had
  # been different, is a network that gives the same to every input.
  defp samples(state, {different, all, what}, where) when all >= 4 do
    alike? = different <= max(1, div(all, 4))
    varied? = different > all / 2
    state = %{state | alike: if(alike?, do: state.alike + 1, else: 0)}
    state = %{state | varied: state.varied or varied?}

    cond do
      state.alike >= 3 or (state.alike == 2 and state.varied) ->
        raise_alert(
          state,
          "alike",
          "warning",
          where,
          "The samples are all alike",
          "Of the #{all} #{what} made at #{where}, #{alike(different, what)}, and it was so #{state.alike} times in a row.",
          alike_hint(what)
        )

      alike? ->
        state

      true ->
        resolve(state, "alike")
    end
  end

  defp samples(state, _, _), do: state

  defp alike(1, "images"), do: "all are nearly the same"
  defp alike(1, _), do: "all are the same"
  defp alike(n, _), do: "only #{n} are different"

  defp alike_hint("images"),
    do:
      "In a GAN, the generator collapsed to what the discriminator lets through: a lower learning rate for the generator, or a discriminator that learns faster (a higher rate, more steps). In an autoencoder that samples, the decoder ignores its code: a smaller weight for the KL term. Check too that each sample gets its own noise."

  defp alike_hint(_),
    do:
      "It answers the same whatever it is given: check that each sample gets its own prompt, and that the prompt reaches the model (the attention mask, the end of the text, the padding side). Early in a training, the most common answer comes first."

  ## Steps

  defp step(state, measurements, meta, where) do
    m = stringify(measurements)
    # (Of a training that goes on, the first batch is not of a network that knows nothing.)
    start = if state.from == nil, do: num(meta[:first_loss])
    state = %{state | start: state.start || start}
    # Kept until the loss is a number again.
    first = first_nan(meta) || if(is_number(m[state.loss]), do: nil, else: state.first_nan)
    state = %{state | first_nan: first}
    state = state |> not_finite(m, where) |> no_loss(m, where, state.checks >= 20)
    state = unread(state, :step, m, meta, where)

    case Map.get(m, state.loss) do
      v when is_number(v) -> state |> number_again(nil) |> loss_step(v, where)
      _ -> state
    end
    |> nan_gradient(first_nan(meta), m, where)
  end

  # A loss that is a number, and at the end of an epoch the layers.
  defp number_again(%{gradient?: true} = state, layers) do
    if is_list(layers) and layers != [] and Enum.all?(layers, &finite?(&1.weight)),
      do: resolve(%{state | gradient?: false}, "nan"),
      else: state
  end

  defp number_again(state, _), do: resolve(state, "nan")

  defp first_nan(%{first_nan: %{step: step} = first}) when is_integer(step), do: first
  defp first_nan(_), do: nil

  # Seen in the gradient while the loss is a number: at its next step, or never by who
  # leaves the losses that are not numbers out of the mean (the Trainer of Hugging Face).
  defp nan_gradient(state, nil, _, _), do: state

  defp nan_gradient(state, _first, m, where) do
    if Map.get(m, state.loss) in [:nan, :infinity, :neg_infinity] do
      state
    else
      {before, hint} = before_nan(state)

      raise_alert(
        %{state | survived: nil, gradient?: true},
        "nan",
        "critical",
        where,
        "The gradient became NaN or infinite",
        before <> after_nan(%{survived: nil}),
        hint
      )
    end
  end

  # A loss that is not a number is the end of the training; a precision of 0/0 or a
  # perplexity too large for a float is nothing to it.
  defp not_finite(state, m, where) do
    # (A text, nil or true is no measure at all.)
    bad = for {k, v} <- m, v in [:nan, :infinity, :neg_infinity], do: k
    {losses, metrics} = Enum.split_with(bad, &training_loss?(state, m, &1))

    cond do
      losses != [] -> nan_loss(state, losses, where)
      match?(%{"nan" => %{active: true}}, state.alerts) and not is_map_key(m, state.loss) -> state
      true -> nan_metrics(state, m, metrics, where)
    end
    |> Map.update!(:loss?, &(&1 or is_map_key(m, state.loss)))
  end

  # A training whose loss has another name: all that is said here of the loss would be
  # silence, and silence reads as health.
  defp no_loss(%{loss?: true} = state, _, _, _), do: resolve(state, "no_loss")

  defp no_loss(state, m, where, true) do
    case for {name, v} <- m,
             is_number(v),
             name =~ ~r/^(?!validation_).*(loss|nll|bce|cross_?entropy)/,
             do: name do
      [] ->
        state

      [name] ->
        raise_alert(
          state,
          "no_loss",
          "info",
          where,
          "The loss is not being checked",
          "No measurement is called #{inspect(state.loss)} (there is #{name}).",
          "Say which one it is, loss: #{inspect(name)}, to have it checked for divergence, spikes, a plateau and overfitting."
        )

      # Followed one by one, those of a healthy GAN are "back where they started" and "going
      # up": each network's loss rises as the other gets better.
      names ->
        raise_alert(
          state,
          "no_loss",
          "info",
          where,
          "The losses are only checked for NaN",
          "No measurement is called #{inspect(state.loss)} (there are #{Enum.join(names, ", ")}).",
          "If one of them is what the whole training lowers, name it (loss:) to have it checked for divergence, spikes, a plateau and overfitting. In a GAN none is, so leave it: each loss rises when the other network gets better. What it draws says more (Tycho.Kino.Samples)."
        )
    end
  end

  defp no_loss(state, _, _, _), do: state

  # The validation loss comes once an epoch: the steps in between, without it, do not say
  # that it is fine again.
  defp nan_metrics(state, m, bad, where) do
    names = Enum.uniq(Enum.reject(state.nan_metrics, &is_map_key(m, &1)) ++ bad)
    state = %{state | nan_metrics: names}

    cond do
      names == [] -> resolve(state, "nan_metric")
      bad == [] -> state
      true -> nan_metric(state, names, where, state.loss? or is_map_key(m, state.loss))
    end
  end

  # Without the loss by its name, any training loss: a GAN has two.
  defp training_loss?(%{loss: loss}, m, name) do
    name == loss or
      (not is_map_key(m, loss) and name =~ "loss" and not String.starts_with?(name, "validation"))
  end

  defp nan_loss(state, names, where) do
    {before, hint} = before_nan(state)
    # What was said of a metric said that the loss is still a number.
    state = forget(%{state | nan_metrics: [], gradient?: false}, "nan_metric")

    state =
      if match?(%{active: true}, state.alerts["nan"]), do: state, else: %{state | survived: nil}

    raise_alert(
      state,
      "nan",
      "critical",
      where,
      "#{Enum.join(names, ", ")} became NaN or infinite",
      before <> after_nan(state),
      hint
    )
  end

  defp after_nan(%{survived: nil}),
    do: "Weights updated with it are NaN too, and a training does not recover from that."

  defp after_nan(%{survived: where}),
    do:
      "The weights are still numbers at #{where}, so the training goes on: the validation loss " <>
        "says how. A loss that is the mean of the steps so far, as that of Axon, stays NaN " <>
        "after a single one."

  # The weights at the end of an epoch whose loss is NaN: updates that are not finite may
  # have been left out.
  defp survived(%{alerts: %{"nan" => %{active: true} = nan}} = state, meta, where) do
    norms =
      case meta do
        %{layers: [_ | _] = layers} ->
          Enum.map(layers, & &1.weight)

        %{params: %{} = params} ->
          for {_, t} <- Tycho.Topology.tensors(Tycho.Landscape.data(params)), do: norm(t)

        _ ->
          nil
      end

    if norms do
      ok? = norms != [] and Enum.all?(norms, &finite?/1)
      was = after_nan(state)
      state = %{state | survived: if(ok?, do: where)}
      nan = %{nan | detail: String.replace(nan.detail, was, after_nan(state))}
      put_in(state.alerts["nan"], nan)
    else
      state
    end
  end

  defp survived(state, %{params: params}, _) when params != nil, do: %{state | survived: nil}
  defp survived(state, %{layers: [_ | _]}, _), do: %{state | survived: nil}
  defp survived(state, _, _), do: state

  # A learning rate too high makes the loss climb first; a NaN in a row of the data comes
  # out of nowhere.
  defp before_nan(%{first_nan: %{source: source} = first} = state) do
    last = num(first[:value]) || List.first(state.window)
    climbed? = last != nil and state.first != [] and last > 1.05 * abs(started(state))
    {said, hint} = born(source, first.step, last && fmt(last))

    if climbed? do
      {said <> "It had climbed from #{fmt(started(state))}. ", climbed_hint(hint)}
    else
      {said, hint}
    end
  end

  defp before_nan(%{window: [last | _]} = state) do
    from = started(state)

    if last > from + 0.05 * abs(from) do
      {"It had climbed to #{fmt(last)}, from #{fmt(from)} #{if state.from, do: "at epoch #{state.from + 1}, where this goes on from", else: "at the start"}. ",
       climbed_hint("Look at the data: Tycho.Data.check/3 counts the NaN and infinite values.")}
    else
      {"It was #{fmt(last)} just before. ",
       "The loss was not climbing, so look at the data first: Tycho.Data.check/3 counts the NaN and infinite values. Then for a logarithm or a division by 0 in the loss or in a layer of yours. If there is none, lower the learning rate or clip the gradients (Polaris.Updates.clip_by_global_norm)."}
    end
  end

  defp before_nan(_state),
    do:
      {"",
       "Check the data for NaN and infinite values (Tycho.Data.check/3 counts them). If there are none, lower the learning rate, normalize the inputs, or clip the gradients (Polaris.Updates.clip_by_global_norm)."}

  # A climb of a twentieth can be the rows of a batch: what to look at if it was.
  defp climbed_hint(otherwise),
    do:
      "Lower the learning rate (3 to 10 times), or clip the gradients (Polaris.Updates.clip_by_global_norm). Normalized inputs help too. If it comes back at the same place, the cause may be another. " <>
        otherwise

  defp born(source, step, last) when source in ["step", nil] do
    {if(source,
       do: "The first one was at step #{step}, in its loss or in its gradient. ",
       else:
         "The first one was seen at step #{step}" <>
           if(last, do: ", after a loss of #{last}. ", else: ". ")
     ),
     "Look at the batch of that step: torch.isfinite(x).all(). Then for what overflows: float16 " <>
       "(under torch.autocast, use dtype=torch.bfloat16, or a torch.amp.GradScaler), a " <>
       "logarithm, a square root or a division at 0. " <>
       "torch.autograd.set_detect_anomaly(True) stops at the operation."}
  end

  defp born("gradient", step, last) do
    {"The first one was in the gradient of step #{step}" <>
       if(last, do: ", whose loss was still a number (#{last}). ", else: ". "),
     "Something overflows on the way back. The usual ones: float16 (under torch.autocast, use " <>
       "dtype=torch.bfloat16, or a torch.amp.GradScaler), a square root or a norm of 0, a " <>
       "division by almost 0. torch.autograd.set_detect_anomaly(True) stops at the operation."}
  end

  defp born(_loss, step, last) do
    {"The first one was the loss of step #{step}, and none was seen in a gradient before it" <>
       if(last, do: " (the loss was #{last}). ", else: ". "),
     "Look at the batch of that step first: torch.isfinite(x).all(). Then for a logarithm or a " <>
       "division by 0 in the loss or in a layer of yours, and for numbers past 65504 in float16 " <>
       "(under torch.autocast, use dtype=torch.bfloat16)."}
  end

  defp nan_metric(state, names, where, loss?) do
    of_loss = "validation_" <> state.loss
    many? = length(names) > 1
    title = "#{Enum.join(names, ", ")} #{if many?, do: "are", else: "is"} NaN or infinite"

    cond do
      not loss? ->
        raise_alert(
          state,
          "nan_metric",
          "warning",
          where,
          title,
          "No measurement is called #{inspect(state.loss)}, so nothing can be said of the loss.",
          "If this is the loss, give its name: loss: #{inspect(hd(names))}. It is then watched from the start, and NaN in it is critical."
        )

      of_loss in names ->
        raise_alert(
          state,
          "nan_metric",
          "warning",
          where,
          title,
          "The training loss is still a number.",
          "Look for NaN in the validation rows (Tycho.Data.check/3 with test: counts them), and for a right answer given a probability of exactly 0. If the weights are NaN as well, it was the last steps that broke them: lower the learning rate."
        )

      true ->
        raise_alert(
          state,
          "nan_metric",
          "info",
          where,
          title,
          "The loss is still a number, so the training goes on.",
          "Usually a metric with nothing to divide by (a precision when no row is answered yes, an AUC with a single class), or too large for a float (a perplexity at the start)."
        )
    end
  end

  # The training loss is a number that nobody can say: what follows a huge one is lost in the
  # rounding of the mean of all of them. What was said of its last values is no longer so, and
  # nothing more can be, until it is read again (by the events that could not).
  defp unread(state, kind, m, meta, where) do
    case {m[state.loss], Tycho.Metric.unread(meta)[state.loss]} do
      {v, _} when is_number(v) ->
        state = %{
          state
          | unread: Map.delete(state.unread, kind),
            highest: highest(state, v, where)
        }

        if state.unread == %{}, do: resolve(state, "unread_loss"), else: state

      {_, %{under: limit}} ->
        # Between two epochs, the steps know less of it.
        state = %{state | blown: nil, unread: Map.put(state.unread, kind, limit)}

        ~w(diverging spikes noisy plateau)
        |> Enum.reduce(state, &resolve(&2, &1))
        |> unread_loss(state.unread[:epoch] || limit, where)

      _ ->
        state
    end
  end

  defp highest(%{highest: {v, _} = highest}, now, _) when v >= now, do: highest
  defp highest(_, now, where), do: {now, where}

  defp unread_loss(state, limit, where) do
    from = started(state)

    why =
      case state.highest do
        {v, at} when is_number(from) and v > 100 * abs(from) ->
          "It #{if state.from, do: "went on from", else: "started at"} #{fmt(from)} and was #{fmt(v)} at #{at}: next to that, "

        _ ->
          "After so many steps, "
      end

    raise_alert(
      state,
      "unread_loss",
      "warning",
      where,
      "The training loss can no longer be read",
      "All that is known of it is that it is below #{Tycho.Control.number(limit)}. " <>
        why <>
        "what comes now is lost in the rounding of the mean that Axon keeps of all the losses, in 32 bits. Until it can be read, it is not checked for divergence, spikes, a plateau or overfitting.",
      "The weights are not touched by this, and the other metrics are right: " <>
        if(Enum.any?(state.epochs, fn {_, _, v} -> v != nil end),
          do: "the validation loss says how the training goes. ",
          else: "to know how the training goes, give rows to validation: in Tycho.Axon.attach/2. "
        ) <>
        "If one loss was huge, look for rows with a wrong number in them (Tycho.Data.check/3), or for a learning rate too high at the start."
    )
  end

  defp loss_step(state, v, where) do
    window = Enum.take([v | state.window], @window)
    first = if length(state.first) < 10, do: state.first ++ [v], else: state.first

    state = %{
      state
      | window: window,
        first: first,
        lowest: min(state.lowest || v, v),
        readings: state.readings + 1
    }

    state |> diverging(v, where) |> spikes(v, where) |> noisy(where)
  end

  # How far above `from` a loss is, where 1 is as high as it: their ratio, or, once the loss
  # has been negative (when a ratio means nothing), against how far it has come.
  defp times(state, v, from) do
    case scale(state, from) do
      s when s > 0 -> 1 + (v - from) / s
      _ -> 1.0
    end
  end

  defp scale(%{lowest: lowest} = state, from) when is_number(lowest) and lowest < 0,
    do: Enum.max([abs(from), from - lowest, spread(Enum.take(state.first, 5))])

  defp scale(state, from), do: if(from > 0, do: from, else: spread(Enum.take(state.first, 5)))

  defp spread([]), do: 0.0
  defp spread(list), do: Enum.max(list) - Enum.min(list)

  defp signed?(state), do: is_number(state.lowest) and state.lowest < 0

  # Where the loss started: that of the first batch when the events say it, or the middle of
  # the first readings.
  defp started(%{start: start}) when is_number(start), do: start
  defp started(%{first: [_ | _] = first}), do: median(Enum.take(first, 5))
  defp started(_), do: nil

  # One high reading is a spike; three in a row are not. The loss of a single batch can be
  # low by chance, and takes far more. A reading that is enormous may still be one row with a
  # wrong number in it: the next one says whether the network came out of it.
  defp diverging(state, v, where) do
    from = median(Enum.take(state.first, 5))
    last = Enum.take(state.window, 3)

    enormous? = state.start != nil and times(state, v, state.start) > 100

    cond do
      state.blown != nil and v > state.start and above_usual?(state, v) ->
        blown_up(state, v, where)

      enormous? and match?(%{"diverging" => %{active: true}}, state.alerts) ->
        diverged(state, v, state.start, "100", where)

      length(state.first) >= 5 and Enum.all?(last, &(times(state, &1, from) > 5)) ->
        fell? =
          state.start != nil and not enormous? and not signed?(state) and from < state.start / 2

        diverged(%{state | fell: fell?}, v, from, "5", where)

      enormous? ->
        %{state | blown: {v, where}}

      true ->
        resolve(%{state | blown: nil}, "diverging")
    end
  end

  # The first batch may have been an easy one, as when a few rows hold most of the loss (a
  # price, an amount): every reading is then far above it. Out of a reading that was enormous,
  # the loss is back where it was, and not above it.
  defp above_usual?(state, v) do
    case Enum.drop(state.window, 2) do
      [_, _, _, _, _ | _] = before -> v > 2 * median(before)
      _ -> true
    end
  end

  # Said at the second reading, and it is since the first.
  defp blown_up(%{blown: {v, since}, start: from} = state, now, where) do
    detail =
      "It was #{fmt(v)} at #{since}, " <>
        if(signed?(state), do: "from", else: "more than 100× the") <>
        " #{fmt(from)} it started at, and is #{fmt(now)} now."

    state = diverged(%{state | blown: nil}, detail, since)
    put_in(state.alerts["diverging"].last, where)
  end

  defp diverged(state, v, from, times, where) do
    detail =
      if signed?(state),
        do:
          "It is #{fmt(v)}: it #{if state.from, do: "went on from", else: "started at"} #{fmt(from)} and has been as low as #{fmt(state.lowest)}.",
        else:
          "It is #{fmt(v)}, more than #{times}× the #{fmt(from)} " <>
            which_loss(state, from)

    diverged(state, detail, where)
  end

  defp which_loss(state, from) do
    cond do
      state.from -> "it went on from, at epoch #{state.from + 1}."
      from == state.start or state.readings == 0 -> "it started at."
      true -> "of its first readings."
    end
  end

  defp diverged(state, detail, where) do
    raise_alert(
      state,
      "diverging",
      "critical",
      where,
      "The loss is diverging",
      detail,
      diverging_advice(state)
    )
  end

  # Sorted by class, the network learns a class and unlearns it with the next: it can still
  # learn, and with a lower rate it goes on failing.
  @shuffled_first "The loss had gone well below where it started, and jumped back. See first that the rows are shuffled: sorted by their answer, it does that where the answer changes, and a lower learning rate does not cure it."

  defp diverging_advice(%{fell: true}),
    do:
      "#{@shuffled_first} If they are, the learning rate is probably too high: try 3 to 10 times lower. If the loss comes back down by itself, look for rows with a wrong number in them (Tycho.Data.check/3)."

  defp diverging_advice(_),
    do:
      "The learning rate is probably too high: try 3 to 10 times lower. If the loss comes back down by itself, look for rows with a wrong number in them (Tycho.Data.check/3), and see that the rows are shuffled: sorted by their answer, the loss jumps where the answer changes."

  # Far above: beyond the highest of the last calm readings by as much as they spread.
  # Counting standard deviations, the batches of a healthy training get there every day.
  defp spikes(%{calm: calm} = state, v, where) when length(calm) >= 20 do
    {low, high} = Enum.min_max(calm)

    cond do
      v <= high + (high - low) or times(state, v, mean(calm)) < 1.2 ->
        %{calm(state, v) | high: 0} |> spiked(nil, where)

      # It stays up there: the loss is at another level now.
      state.high >= 2 ->
        %{state | calm: [v], high: 0}

      state.high > 0 ->
        %{state | high: state.high + 1}

      true ->
        %{state | high: 1, spikes: [state.readings | state.spikes]} |> spiked(v, where)
    end
  end

  defp spikes(state, v, _), do: calm(state, v)

  defp calm(state, v), do: %{state | calm: Enum.take([v | state.calm], @window)}

  defp spiked(state, v, where) do
    recent = Enum.filter(state.spikes, &(&1 > state.readings - @span))
    state = %{state | spikes: recent}

    cond do
      length(recent) < 3 ->
        resolve(state, "spikes")

      v == nil ->
        state

      true ->
        raise_alert(
          state,
          "spikes",
          "warning",
          where,
          "Loss spikes",
          "#{length(recent)} times the loss jumped far above its recent values (last one: #{fmt(v)} against a mean of #{fmt(mean(state.calm))}).",
          "Usually a learning rate a bit too high or a few bad batches (outliers, wrong labels). Try a lower rate, a learning-rate warmup, or gradient clipping."
        )
    end
  end

  # Of the readings that are no spikes: one of those is not a loss that bounces.
  defp noisy(%{calm: window} = state, where) when length(window) >= @window do
    {recent, older} = window |> Enum.split(div(@window, 2))
    {mean, sd} = mean_sd(window)
    scale = scale(state, if(signed?(state), do: started(state), else: mean))

    # Near 0 the few examples still wrong decide the loss of a batch: it always bounces.
    # And a loss that goes down by epoch does go down, whatever the batches do.
    if scale > 0 and sd / scale > 0.25 and mean(recent) >= mean(older) - 0.02 * scale and
         not learned?(state, mean) and not falling?(state) do
      varies =
        if signed?(state), do: fmt(sd), else: "#{round(sd / mean * 100)}%"

      {level, hint} =
        cond do
          state.from != nil ->
            {"info",
             "With small batches some of this is only which rows fall in each. To go lower: a learning rate that goes down along the training, or bigger batches."}

          mean > 0.5 * started(state) ->
            {"warning", "Try a lower learning rate or bigger batches."}

          true ->
            {"info",
             "More than half of the loss it started with is gone, and with small batches some of this is only which rows fall in each. To go lower: a learning rate that goes down along the training, or bigger batches."}
        end

      raise_alert(
        state,
        "noisy",
        level,
        where,
        if(level == "info",
          do: "The loss bounces",
          else: "The loss bounces, and its last readings do not go down"
        ),
        "Over the last #{@window} readings it varies ±#{varies} around #{fmt(mean)}" <>
          if(level == "info",
            do: ": if it still goes down, it does not show in them.",
            else: " with no downward trend."
          ),
        hint
      )
    else
      resolve(state, "noisy")
    end
  end

  defp noisy(state, _), do: state

  ## Epochs

  defp epoch(state, measurements, meta, where) do
    m = stringify(measurements)
    train = m[state.loss]
    val = m["validation_" <> state.loss]
    e = meta[:epoch] || length(state.epochs)

    state =
      if is_number(train) or is_number(val),
        do: %{
          state
          | epochs: state.epochs ++ [{e, num(train), num(val)}],
            lowest: Enum.min(Enum.filter([state.lowest, train, val], &is_number/1))
        },
        else: state

    state =
      case m["validation_accuracy"] do
        a when is_number(a) -> put_in(state.accuracy[e], a)
        _ -> state
      end

    # A training that reports steps has said at which of them it was.
    state =
      cond do
        is_number(train) -> state |> number_again(meta[:layers]) |> not_finite(m, where)
        train != nil and is_map_key(state.alerts, "nan") -> state
        true -> not_finite(state, m, where)
      end
      |> no_loss(m, where, true)
      |> unread(:epoch, m, meta, where)

    state =
      case meta[:validation_parts] do
        parts when is_list(parts) and length(parts) != 1 and is_number(val) ->
          put_in(state.parts[e], parts)

        _ ->
          state
      end

    state
    |> diverging_by_epoch(where)
    |> last_step_only(meta[:last_step_only], where)
    |> other_loss(meta[:other_loss], where)
    |> always_one(meta[:always_one], where)
    |> stuck_averages(meta[:params], where)
    |> plateau(where)
    |> overfitting(where)
    |> apart(where)
    |> gradients(gradient_norms(meta), train, on_purpose(meta), where)
    |> weights(meta, on_purpose(meta), where)
    |> survived(meta, where)
    |> dead(meta[:params], where)
    |> then(&one_class(&1, answers(&1, m, val), meta[:baseline], m["accuracy"], where))
  end

  # A loop that sends only its epochs: each is the mean of many steps, and two are enough.
  defp diverging_by_epoch(%{readings: 0} = state, where) do
    series = for {_, t, _} <- state.epochs, is_number(t), do: t

    with [from | [_ | _] = later] <- series,
         v = List.last(later) do
      cond do
        times(state, v, from) > 100 ->
          diverged(state, v, from, "100", where)

        length(later) >= 2 and Enum.all?(Enum.take(later, -2), &(times(state, &1, from) > 5)) ->
          diverged(state, v, from, "5", where)

        true ->
          resolve(state, "diverging")
      end
    else
      _ -> state
    end
  end

  defp diverging_by_epoch(state, _where), do: state

  # Not the training's fault, and nothing in its curves says it: the loss goes down, on what
  # the last step tells.
  defp last_step_only(state, %{layers: [_ | _] = layers, nx: nx}, where) do
    many? = length(layers) > 1

    raise_alert(
      state,
      "last_step_only",
      "critical",
      where,
      "#{Enum.join(layers, ", ")} #{if many?, do: "learn", else: "learns"} from the last step alone",
      "Nx #{nx} gets the gradient of a recurrent layer wrong: it is that of the last step of " <>
        "the sequence, and what came before it teaches nothing, neither to the layer nor to " <>
        "those before it.",
      "Give #{if many?, do: "each of them", else: "it"} unroll: :static, as in Axon.lstm(x, 32, unroll: :static): the gradient is then right. Or update: it is also right with Nx 1.0 or later (Axon 0.9)."
    )
  end

  defp last_step_only(state, _, _), do: state

  defp other_loss(state, %{inside: inside, outside: outside}, where)
       when is_number(inside) and is_number(outside) do
    raise_alert(
      state,
      "other_loss",
      "critical",
      where,
      "The training lowers another loss than the one it was given",
      "Of the same answers, it is #{fmt(inside)} in the step of the training and " <>
        "#{fmt(outside)} outside it. Axon's categorical_cross_entropy forgets sparse: true " <>
        "when the model ends in a softmax: the index of the class counts as a weight on all " <>
        "the classes, and what is taught is to answer them all alike.",
      "Take the softmax out of the model and give the loss from_logits: true, or keep it and give one-hot targets. Then train again: nothing was learned from the targets."
    )
  end

  defp other_loss(state, _, _), do: state

  defp always_one(state, true, where) do
    raise_alert(
      state,
      "always_one",
      "critical",
      where,
      "The model answers 1 to every row",
      "Its one output was exactly 1 for all the rows of the first batch, before any update, " <>
        "and still is for those of the last one. A softmax over a single output does that: it " <>
        "divides each output by the sum of those of its row, and here that is itself. The " <>
        "loss may go down all the same, when it is taken from the score before the softmax.",
      "For yes or no, end the model in a sigmoid; for a number, in no activation; for classes, give it one output for each of them."
    )
  end

  defp always_one(state, _, _), do: state

  # In training a batch norm uses the numbers of the batch, and outside it the averages it
  # kept. Never written (0 and 1), the validation loss is that of another function: it goes up
  # while the training is fine, which is not overfitting.
  defp stuck_averages(state, nil, _where), do: state

  defp stuck_averages(state, params, where) do
    case stuck(params, nil) do
      [] ->
        resolve(state, "stuck_averages")

      names ->
        names = Enum.sort_by(names, &Tycho.Topology.natural_order/1)
        many? = length(names) > 1

        state
        |> resolve("overfitting")
        |> resolve("validation_up")
        |> raise_alert(
          "stuck_averages",
          "critical",
          where,
          "#{some(names)} never #{if many?, do: "update their", else: "updates its"} averages",
          "Outside training a batch norm uses the averages it kept, and " <>
            "#{if many?, do: "those of these are", else: "those of this one are"} still the " <>
            "0 and 1 of the start, though #{if many?, do: "they have", else: "it has"} been " <>
            "trained. The predictions and the validation are wrong, and the training loss is not.",
          "Axon loses them when a layer is used twice and the branch with the batch norm comes first. Put the connection that skips first: Axon.add(skip, branch), Axon.concatenate([skip, branch]). Then train again: the averages of this training are lost."
        )
    end
  end

  defp some(names) when length(names) <= 4, do: Enum.join(names, ", ")

  defp some(names),
    do: Enum.join(Enum.take(names, 3), ", ") <> " and #{length(names) - 3} more"

  # The scale or the shift moved, and the averages did not.
  defp stuck(%{"mean" => %Nx.Tensor{} = mean, "var" => %Nx.Tensor{} = var} = p, name) do
    moved? = differs?(p["gamma"], 1) or differs?(p["beta"], 0)
    if moved? and not differs?(mean, 0) and not differs?(var, 1), do: [name], else: []
  end

  defp stuck(%{__struct__: Axon.ModelState, data: data}, name), do: stuck(data, name)

  defp stuck(%{} = params, name) when not is_struct(params) do
    Enum.flat_map(params, fn {k, p} -> stuck(p, if(name, do: "#{name}.#{k}", else: "#{k}")) end)
  end

  defp stuck(_, _), do: []

  defp differs?(%Nx.Tensor{} = t, n),
    do: t |> Nx.not_equal(n) |> Nx.any() |> Nx.to_number() == 1

  defp differs?(_, _), do: false

  # The accuracy, unless the outputs are NaN: the largest of them is then the first class,
  # which is no answer. (Some losses of NaN outputs are numbers.)
  defp answers(state, m, val) do
    broken? = val == :nan or match?(%{"nan_weights" => %{active: true}}, state.alerts)
    if broken?, do: :none, else: m["validation_accuracy"]
  end

  # With 1 fraud in 600 payments, a network that finds one in eight of them is right 99.9% of
  # the time. Its errors say it: as many as those of always giving the same answer. Every
  # training starts there, so it is only said from the third epoch on, and forgotten when
  # it is over.
  defp one_class(state, accuracy, %{rows: n, accuracy: base} = baseline, trained, where)
       when is_number(accuracy) and map_size(state.accuracy) >= 3 do
    wrong = round((1 - accuracy) * n)
    always = round((1 - base) * n)

    # What chance alone does to the difference of two such counts.
    luck = 2 * :math.sqrt(always)

    # Of many classes the most common one is rare: 20% right against 1% is still wrong 0.81
    # times as often, and hardly better it is not.
    right = accuracy * n
    apart? = right > 1.5 * base * n and right > base * n + 2 * :math.sqrt(base * n)

    if always >= 10 and wrong > 0.8 * always and not apart? do
      raise_alert(
        state,
        "one_class",
        if(wrong > 0.95 * always or base >= 0.9, do: "warning", else: "info"),
        where,
        cond do
          wrong > 1.05 * always and wrong > always + luck ->
            "The answers are worse than always saying the most common class"

          wrong >= always ->
            "The answers are no better than always saying the most common class"

          true ->
            "The answers are hardly better than always saying the most common class"
        end,
        "On validation it is wrong #{wrong} times in #{n} (accuracy #{pct(accuracy)}), and " <>
          "always saying the most common class would be #{always} times (#{pct(base)})." <>
          if(n < 1000 and abs(wrong - always) <= luck and not is_map_key(baseline, :positions),
            do: " On so few rows, #{round(luck)} more or fewer can be chance.",
            else: ""
          ),
        one_class_hint(baseline, trained)
      )
    else
      forget(state, "one_class")
    end
  end

  defp one_class(state, :none, _, _, _), do: forget(state, "one_class")
  defp one_class(state, _, _, _, _), do: state

  # On the training rows it is right far more often than chance: most of what separates that
  # from certainty is gone.
  defp one_class_hint(%{accuracy: base}, trained)
       when is_number(trained) and trained > (1 + base) / 2 and base < 0.9,
       do:
         "On the training rows it is right #{pct(trained)} of the time, and hardly any of that " <>
           "serves here. Before more data or a smaller model, see that each row goes with its own " <>
           "answer, in the training and in the validation (x and y shuffled apart?), and that " <>
           "the validation was prepared as the training was: the same vocabulary, the same " <>
           "scale, the classes in the same order (Tycho.Data.check/3 compares the rows)."

  defp one_class_hint(%{positions: true}, _),
    do:
      "Look at its answers next to the right ones (Tycho.Kino.Samples), and at the overlap (IoU) of each class: the accuracy of all the positions together hides the rare ones. If it hardly finds them: train longer or with another learning rate, then give them a weight in the loss."

  defp one_class_hint(_, _),
    do:
      "Look at what it answers for the rare classes (Tycho.Kino.Confusion). If it hardly finds them: train longer or with another learning rate, then give them a weight in the loss or resample. The probabilities may already tell them apart, and then another threshold is enough (Tycho.Kino.Threshold). If no class is rare, it has learned little that serves here: see that each row goes with its own answer (x and y shuffled apart?)."

  # Almost all of the loss it started with is gone.
  defp learned?(state, loss) do
    from =
      case {started(state), state.epochs} do
        {nil, [{_, first, _} | _]} -> first
        {from, _} -> from
      end

    not signed?(state) and is_number(from) and loss < 0.03 * from
  end

  defp plateau(%{unread: %{epoch: _}} = state, _where), do: state

  defp plateau(state, where) do
    series = for {_, t, _} <- state.epochs, is_number(t), do: t
    from = if state.from == nil, do: started(state)

    with true <- length(series) >= 6,
         last = List.last(series),
         # The lowest of these epochs against the lowest until then: one epoch alone, higher
         # or lower than its neighbors by chance, does not decide it.
         {older, recent} = Enum.split(series, -5),
         {before, now} = {Enum.min(older), Enum.min(recent)} do
      scale = if signed?(state), do: max(abs(before), hd(series) - before), else: before

      # The first batch can be an easy one: what fell since the first epoch did learn, unless
      # it fell from where it had blown up to.
      learned = last < hd(series) - 0.05 * abs(hd(series))
      fell? = learned and not is_map_key(state.alerts, "diverging")
      up? = now > before + 0.05 * abs(before)

      cond do
        # Far above it from the first epoch on: they cannot be compared, or it was undone.
        not signed?(state) and from != nil and last > 2 * from and not fell? and
          hd(series) > 2 * from and last <= 1.05 * hd(series) ->
          raise_alert(
            state,
            "plateau",
            "warning",
            where,
            "The training loss stopped after the first epoch",
            "It is #{fmt(last)} after #{length(series)} epochs, and it was #{fmt(hd(series))} in the first one. That of the first batch, before any update, was #{fmt(from)}.",
            "If a few rows hold most of the loss (a price, an amount), the first batch had none of them, and this may be a training that has converged: compare its error with that of always saying the average, and try the log of the target. If not, the first steps undid the network: start again with a learning rate 3 to 10 times lower."
          )

        from != nil and last > from - 0.05 * abs(from) and not fell? ->
          raise_alert(
            state,
            "plateau",
            "warning",
            where,
            "The training loss is still where it started",
            "It is #{fmt(last)} after #{length(series)} epochs, and it was #{fmt(from)} at the start.",
            unmoved_advice(state)
          )

        # (The start is the loss of a few batches, and which rows they had moves it.)
        not signed?(state) and from != nil and last > 0.75 * from and last > 0.95 * hd(series) ->
          raise_alert(
            state,
            "plateau",
            "warning",
            where,
            "The training loss hardly moves",
            "It is #{fmt(last)} after #{length(series)} epochs, and it was #{fmt(hd(series))} in the first one.",
            unmoved_advice(state)
          )

        # It fell in the first epoch alone, from where its first steps had taken it.
        scale > 0 and no_lower?(state, last) and (before - now) / scale < 0.005 ->
          raise_alert(
            state,
            "plateau",
            "warning",
            where,
            "The training loss is hardly lower than at the start",
            "It is #{fmt(last)} after #{length(series)} epochs, and that of the first batch, before any update, was #{fmt(from)}. " <>
              "It came down only from the #{fmt(hd(series))} of the first epoch, and has stopped.",
            "The first steps probably undid the network, and what they left no longer learns: start again with a learning rate 3 to 10 times lower. If the first batch happened to have easier rows than the others, this may be a training that has converged: the validation says which."
          )

        scale > 0 and (from != nil or last > 0.02 or signed?(state)) and
          not learned?(state, min(before, now)) and (before - now) / scale < 0.005 ->
          raise_alert(
            state,
            "plateau",
            "info",
            where,
            if(up?, do: "The training loss went up", else: "The training loss stopped improving"),
            "The lowest of the last 5 epochs is #{fmt(now)}, and before them it had been at #{fmt(before)}.",
            if(up?,
              do:
                "Usually a learning rate too high for where the training is by now: try one 3 to 10 times lower, or one that goes down along the training.",
              else:
                "If it is still high: another learning rate, a schedule that lowers it later, a bigger model or better features. If validation is fine, it may simply have converged."
            )
          )

        true ->
          resolve(state, "plateau")
      end
    else
      _ -> resolve(state, "plateau")
    end
  end

  defp unmoved_advice(%{alerts: %{"diverging" => _}, fell: true}),
    do:
      "#{@shuffled_first} If they are, the learning rate was probably too high, and what that left of the network may learn no more: start again with one 3 to 10 times lower."

  defp unmoved_advice(%{alerts: %{"diverging" => %{since: since}}}),
    do:
      "It had blown up at #{since}, probably of a learning rate too high, and what that left of the network may learn no more. Start again with one 3 to 10 times lower."

  defp unmoved_advice(_),
    do:
      "The learning rate may be far too low, or so high that it undid the network in its first steps: Tycho.LRFinder shows which. Or the inputs say little of the answer, and the first epoch already took what there was. If it is none of these, see that each row still goes with its own answer (that x and y were shuffled together), and that the inputs are normalized. (A network that had already learned this starts low and stays there: then there is nothing wrong.)"

  defp overfitting(%{alerts: %{"stuck_averages" => %{active: true}}} = state, _), do: state

  defp overfitting(state, where) do
    rows = for {e, t, v} <- state.epochs, is_number(v), do: {e, t, v}

    case rows do
      [{_, _, first} | _] = rows when length(rows) >= 4 ->
        {be, bt, bv} = Enum.min_by(rows, &elem(&1, 2))
        {e, t, v} = List.last(rows)
        scale = if signed?(state), do: max(abs(bv), (started(state) || first) - bv), else: bv

        if e - be >= 3 and v > bv + 0.02 * scale and is_number(t) and is_number(bt) and t < bt and
             still_falling?(state, rows, be, t) do
          worse = if signed?(state) or bv == 0, do: "", else: " (#{rise(v / bv)})"

          detail =
            "Validation loss was best at epoch #{be + 1} (#{fmt(bv)}#{if state.from, do: "; nothing is known here of those before epoch #{state.from + 1}"}) and is #{fmt(v)} now#{worse}, while the training loss #{if climbed?(rows, be), do: "is lower than it was then", else: "kept falling"} (#{fmt(bt)} → #{fmt(t)})." <>
              accuracy_text(state.accuracy[be], state.accuracy[e], be)

          if by_the_rows?(state.parts[be], state.parts[e]) do
            state
            |> resolve("overfitting")
            |> raise_alert(
              "validation_up",
              "info",
              where,
              "The validation loss went up, perhaps by chance",
              detail <>
                if(state.parts[e] == [],
                  do:
                    " The validation rows are too few to tell: which ones they are may explain the rise.",
                  else:
                    " It did not in every part of the validation rows: which rows are in it may explain the rise."
                ),
              "Wait before stopping it: if it is overfitting, it goes on. More validation rows tell sooner."
            )
          else
            state
            |> resolve("validation_up")
            |> raise_alert(
              "overfitting",
              "warning",
              where,
              "Overfitting",
              detail,
              overfitting_advice(state.accuracy[be], state.accuracy[e]) <>
                if(state.parts[e],
                  do: "",
                  else:
                    " With a few hundred validation rows or less, let it go on for some epochs before deciding: a rise this short can be in the choice of the rows."
                )
            )
          end
        else
          # With no training loss to compare, what was found is not over while the validation
          # stays up there.
          if t == nil and v > bv + 0.02 * scale,
            do: state,
            else: state |> resolve("overfitting") |> resolve("validation_up")
        end

      _ ->
        state
    end
  end

  # Below the epoch after the best one too: when the best is the first epoch, its loss is the
  # mean of steps that had learned nothing, or that had blown up, and to come down from there
  # is not to fit the training rows more and more. Nor is a loss no lower than at the start, or
  # one that came down in the epoch after it and then stayed (a dead network after a loss that
  # blew up), or one that only bounces: it has to be lower than it ever was up to the second epoch
  # after the best, by as much as the validation has to rise.
  defp still_falling?(state, rows, best, now) do
    {before, later} = Enum.split_while(rows, fn {e, _, _} -> e <= best end)
    least = for({_, t, _} <- before ++ Enum.take(later, 2), is_number(t), do: t) |> Enum.min()
    margin = if signed?(state), do: 0.005, else: 0.02

    least - now > margin * abs(least) and not no_lower?(state, now)
  end

  # Did it go up on the way, by a tenth or more of the lowest until then?
  defp climbed?(rows, best) do
    since = for {e, t, _} <- rows, e >= best, is_number(t), do: t

    since
    |> Enum.scan({nil, false}, fn t, {least, _} ->
      {min(t, least || t), least != nil and t - least > 0.1 * abs(least)}
    end)
    |> Enum.any?(&elem(&1, 1))
  end

  # Is it still at, or back to, the loss of the first batch, before any update?
  defp no_lower?(%{start: start} = state, now),
    do: is_number(start) and not signed?(state) and now > 0.95 * start

  # The same rows at two epochs, in ten parts: is what the loss rose in each more than what it
  # varies from one to another? (On 345 ordinary trainings with 100 to 1000 validation rows,
  # against 2000 to 10,000 other rows: the first time it showed, a rise of 2% alone was wrong
  # about the network in 23% of them, and this one in 7%.)
  defp by_the_rows?([], []), do: true

  defp by_the_rows?([_, _ | _] = before, [_, _ | _] = now) when length(before) == length(now) do
    rises = Enum.zip_with(before, now, &if(is_number(&1) and is_number(&2), do: &2 - &1))

    if Enum.any?(rises, &is_nil/1) do
      false
    else
      n = length(rises)
      mean = mean(rises)
      sum = rises |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
      mean < 2 * :math.sqrt(sum / (n - 1) / n)
    end
  end

  defp by_the_rows?(_, _), do: false

  # The loss of a classifier can climb with its answers still improving: it is sure of its
  # mistakes, and the cross-entropy charges for that. Stopping at the lowest loss would
  # then throw away answers.
  defp overfitting_advice(before, now) do
    stop =
      "Stop earlier (Axon.Loop.early_stop(\"validation_loss\"), run with Tycho.Axon.run/4), get more data, add dropout or weight decay, or use a smaller model."

    cond do
      not is_number(before) or not is_number(now) ->
        stop <>
          " For a classifier, look at the validation accuracy first: it can still be improving."

      now > before + 0.005 ->
        "If the answers are what matters, do not stop there: the probabilities got worse, not the answers. Temperature scaling fixes those (Tycho.Kino.Calibration). If the probabilities matter, stop earlier (Axon.Loop.early_stop(\"validation_loss\"), run with Tycho.Axon.run/4), or add dropout or weight decay."

      true ->
        stop <>
          " If the validation rows were prepared apart from those of training, see first that it was in the same way (the scale, the order of the columns or of the channels): a difference there looks the same."
    end
  end

  # Overfitting takes time: at first the loss of the validation is below the mean of a training
  # epoch, which has the steps before it learned. (Of 1200 ordinary trainings from epoch 1, 8
  # had it 1.5 times above in the first three epochs: bikes of another season, X-rays of another
  # source, and an LSTM that did not answer in evaluation as it did in training.)
  @apart 1.5
  defp apart(%{alerts: %{"stuck_averages" => %{active: true}}} = state, _),
    do: resolve(state, "apart")

  defp apart(state, where) do
    {e, t, v} = List.last(state.epochs, {nil, nil, nil})

    case state.epochs do
      _ when not is_number(t) or not is_number(v) ->
        state

      [{0, _, _}, {1, _, _}, {2, _, _} | _] = epochs ->
        first = Enum.take(epochs, 3)
        above? = fn {_, t, v} -> is_number(t) and is_number(v) and t > 0 and v > @apart * t end

        cond do
          signed?(state) or not Enum.all?(first, above?) or few_rows?(state.parts[2], first) ->
            state

          above?.({e, t, v}) ->
            [{_, t0, v0} | _] = first

            raise_alert(
              state,
              "apart",
              "warning",
              where,
              "The validation is far worse from the first epoch",
              "Its loss was #{fmt(v0)} at epoch 1, #{Float.round(v0 / t0, 1)} times that of training (#{fmt(t0)}), and is #{fmt(v)} now, against #{fmt(t)}. Overfitting rarely shows this early.",
              apart_hint(state.language)
            )

          true ->
            resolve(state, "apart")
        end

      _ ->
        state
    end
  end

  # So few rows that which ones they are may explain it: the same are measured at every epoch.
  defp few_rows?([_, _ | _] = parts, epochs) do
    {_, t, _} = List.last(epochs)

    if Enum.all?(parts, &is_number/1) do
      n = length(parts)
      mean = mean(parts)
      sum = parts |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
      mean - 2 * :math.sqrt(sum / (n - 1) / n) <= t
    else
      false
    end
  end

  defp few_rows?(parts, _), do: parts == []

  defp apart_hint(language) do
    "Measure the loss of some training rows as the validation's is. If it is as high, the difference is in how it is measured: " <>
      if(language == "python",
        do:
          "model.eval() changes the batch norms and the dropout (a layer may have a fault there on one device: try the CPU), or the loss is another one (class weights, label smoothing, a sum in place of a mean).",
        else:
          "the batch norms and the dropout of the :inference mode, or another loss (class weights, label smoothing, a sum in place of a mean)."
      ) <>
      " If it is low, either the network already knows those rows by heart, as when they are repeated in the training set or an epoch has many steps, or the validation rows are of another kind: another time or place, or prepared in another way" <>
      if(language == "python", do: ".", else: " (Tycho.Data.check/3 compares them).")
  end

  defp accuracy_text(before, now, epoch) when is_number(before) and is_number(now),
    do:
      " The validation accuracy was #{pct(before)} at epoch #{epoch + 1} and is #{pct(now)} now."

  defp accuracy_text(_, _, _), do: ""

  # Layers frozen on purpose get no gradient and do not change: that is the idea.
  defp on_purpose(meta), do: meta |> Map.get(:frozen, []) |> List.wrap() |> Enum.map(&to_string/1)

  # `[{layer, norm of its gradient}]`, from the gradients or measured where it trains.
  defp gradient_norms(%{layers: [_ | _] = layers}) do
    case for %{name: name, gradient: g} when g != nil <- layers, do: {name, g} do
      [] -> nil
      norms -> norms
    end
  end

  defp gradient_norms(%{gradients: grads}) when grads != nil,
    do: for({name, p} <- Tycho.Topology.kernel_layers(grads), do: {name, norm(p["kernel"])})

  defp gradient_norms(_), do: nil

  defp gradients(state, nil, _, _, _), do: state
  # With a NaN loss every gradient is NaN or nothing: that is said already.
  defp gradients(%{alerts: %{"nan" => %{active: true}}} = state, _, _, _, _), do: state

  defp gradients(state, layers, loss, on_purpose, where) do
    layers = Enum.reject(layers, fn {name, _} -> name in on_purpose end)
    names = Enum.map(layers, &elem(&1, 0))
    norms = Map.new(layers)

    first = Map.merge(norms, state.grad_first)
    state = %{state | grad_first: first}

    # 100 times the largest that any layer had at first, and not from nothing: in a deep
    # network, the gradient of the first layers goes from 10⁻⁶ to 10⁻³ when it starts to
    # learn. Or huge by itself, for this loss: with a target in the thousands it always is.
    size = if is_number(loss), do: abs(loss), else: 0.0
    largest = largest(first)
    # Until the loss is halfway back to where it began, it takes more than one as large as the
    # loss itself: a network that learns its rows by heart gets there from almost nothing, with
    # a loss that goes up and down on its way, and nothing breaks.
    least = min(1.0, size) * if(still_down?(state), do: 10, else: 1)

    exploding =
      for n <- names,
          g = norms[n],
          not finite?(g) or g > 1.0e3 * max(1.0, size) or
            (largest > 0 and g > 100 * largest and g > least),
          do: n

    largest = largest(norms)
    top = Enum.find(names, &(norms[&1] == largest))

    vanishing = vanishing(for n <- names, do: {n, norms[n]})

    state =
      if exploding != [] do
        raise_alert(
          state,
          "exploding",
          "critical",
          where,
          "Exploding gradients",
          "In #{layers_text(state, exploding, names)}: norm #{values_text(exploding, norms, &fmt/1)}.",
          "Clip the gradients (Polaris.Updates.clip_by_global_norm), lower the learning rate, or check the initialization and the input scale."
        )
      else
        resolve(state, "exploding")
      end

    if vanishing != [] do
      raise_alert(
        state,
        "vanishing",
        if(done?(state), do: "info", else: "warning"),
        where,
        "Vanishing gradients",
        vanishing_text(state, vanishing, names, norms, top),
        if(done?(state), do: @little_left, else: vanishing_advice(state))
      )
    else
      resolve(state, "vanishing")
    end
  end

  # What there is to correct sends the gradient: with the loss nearly gone it goes too.
  defp done?(%{epochs: epochs} = state) do
    case List.last(epochs) do
      {_, loss, _} when is_number(loss) -> learned?(state, loss)
      _ -> false
    end
  end

  # The training loss fell, and of what it fell it has not given back half.
  defp still_down?(%{epochs: epochs}) do
    case for({_, t, _} <- epochs, is_number(t), do: t) do
      [first, _ | _] = losses ->
        lowest = Enum.min(losses)
        lowest < first and List.last(losses) <= lowest + (first - lowest) / 2

      _ ->
        false
    end
  end

  @doc false
  # The layers, of `[{name, norm of its gradient}]`, whose gradient vanishes: practically zero,
  # or 10⁴ times below the layer that gets the most: the error barely reaches these layers,
  # whatever the scale of the loss. The same rule here and in the widgets that mark them.
  def vanishing(norms) do
    largest = largest(Map.new(norms))
    for {n, g} <- norms, finite?(g) and (g < 1.0e-7 or g < largest * 1.0e-4), do: n
  end

  defp largest(norms),
    do: norms |> Map.values() |> Enum.filter(&finite?/1) |> Enum.max(fn -> 0.0 end)

  defp vanishing_advice(%{alerts: %{"diverging" => _}, fell: true}),
    do:
      "#{@shuffled_first} If they are, the learning rate was probably too high, and what that left of the network may give every input the same answer: start again with one 3 to 10 times lower."

  defp vanishing_advice(%{alerts: %{"diverging" => %{since: since}}}),
    do:
      "The loss had blown up at #{since}, probably of a learning rate too high, and what that left of the network may give every input the same answer. Start again with one 3 to 10 times lower."

  defp vanishing_advice(_),
    do:
      "Common with saturated sigmoid/tanh or dead ReLUs in deep networks, and after a learning rate too high for them. Try ReLU-family activations, normalization layers, a different initialization, or a lower learning rate."

  defp vanishing_text(state, vanishing, names, norms, top) do
    where = layers_text(state, vanishing, names)
    smallest = vanishing |> Enum.map(&norms[&1]) |> Enum.min()

    if norms[top] * 1.0e-4 > max(smallest, 1.0e-30) and norms[top] > 1.0e-7 do
      "In #{where} the gradient norm is over 10,000 times smaller than in #{top} " <>
        "(#{fmt(smallest)} against #{fmt(norms[top])}): the error barely reaches these layers."
    else
      "In #{where} the gradient of the kernels is practically zero on the rows it is measured on: from them these kernels learn nothing."
    end
  end

  # Measured where it trains: the weights did not come.
  defp weights(state, %{layers: [_ | _] = layers}, on_purpose, where) do
    names = Enum.map(layers, & &1.name)
    broken = for l <- layers, not finite?(l.weight), do: l.name
    ratios = for l <- layers, is_number(l.update), into: %{}, do: {l.name, l.update}
    changes(state, names, broken, ratios, on_purpose, where)
  end

  defp weights(state, %{params: params} = meta, on_purpose, where) when params != nil do
    layers = Tycho.Topology.kernel_layers(params)
    names = Enum.map(layers, &elem(&1, 0))
    kernels = for {n, p} <- layers, into: %{}, do: {n, p["kernel"]}
    norms = Map.new(kernels, fn {n, k} -> {n, norm(k)} end)
    broken = for n <- names, not finite?(norms[n]), do: n

    # The weights of some epochs may not have come: the change is told by epoch.
    epochs = epochs_since(meta[:epoch], state.previous_at)

    ratios =
      for {n, k} <- kernels,
          n not in broken,
          prev = state.previous[n],
          prev && prev.shape == k.shape,
          # NaN when the epoch before was the broken one: a training taken back to before it.
          change = Tycho.Linalg.distance(k, prev),
          is_number(change),
          into: %{} do
        {n, change / max(norms[n], 1.0e-12) / epochs}
      end

    state = %{state | previous: kernels, previous_at: meta[:epoch]}
    changes(state, names, broken, ratios, on_purpose, where)
  end

  defp weights(state, _, _, _), do: state

  defp epochs_since(epoch, before) when is_integer(epoch) and is_integer(before),
    do: max(1, epoch - before)

  defp epochs_since(_, _), do: 1

  # The layers whose weights are not numbers, and how much of each an epoch changed.
  defp changes(state, names, broken, ratios, on_purpose, where) do
    state =
      if broken != [] do
        raise_alert(
          state,
          "nan_weights",
          "critical",
          where,
          "Weights became NaN or infinite",
          "In #{layers_text(state, broken, names)}.",
          # Where it came from is said there, and what to look at first.
          if(match?(%{"nan" => %{active: true}}, state.alerts),
            do: "They came with the loss that is not a number: what to do is in that alert.",
            else:
              "Lower the learning rate and clip the gradients; check the data for NaN or huge values."
          )
        )
      else
        # A training taken back to before it.
        resolve(state, "nan_weights")
      end

    still =
      Map.new(names, fn n ->
        {n,
         if(ratios[n] != nil and ratios[n] < 1.0e-6, do: Map.get(state.still, n, 0) + 1, else: 0)}
      end)

    state = %{state | still: still}
    big = for n <- names, r = ratios[n], is_number(r) and r > 0.5, do: n
    frozen = for n <- names, still[n] >= 3, n not in on_purpose, do: n

    state =
      if big != [] and not (falling?(state) and follows?(state)) do
        raise_alert(
          state,
          "big_updates",
          "warning",
          where,
          "Very large updates",
          "In one epoch the weights of #{layers_text(state, big, names)} changed by #{values_text(big, ratios, &change/1)}.",
          "A healthy layer usually changes around 0.1% per step. The learning rate is probably too high."
        )
      else
        resolve(state, "big_updates")
      end

    if frozen != [] do
      raise_alert(
        state,
        "frozen",
        "info",
        where,
        "Layers stopped changing",
        "#{layers_text(state, frozen, names)}: no visible change for #{Enum.max(Enum.map(frozen, &still[&1]))} epochs.",
        # Not a second advice, which may say the opposite, on what another alert explains.
        if(match?(%{active: true}, state.alerts["vanishing"]),
          do: "Their gradients vanished: what to do is in that alert.",
          else:
            "Fine if training converged. If not: the learning rate may be too low, or the gradients vanished (dead ReLUs, saturated activations)."
        )
      )
    else
      resolve(state, "frozen")
    end
  end

  # Did the training loss go down in this epoch? Weights that start small (those of an
  # embedding) multiply in the first epochs of a training that goes well.
  defp falling?(%{epochs: epochs}) do
    case epochs |> Enum.take(-2) |> Enum.map(&elem(&1, 1)) do
      [before, last] when is_number(before) and is_number(last) -> last < 0.98 * before
      # The first epoch has none before it: many steps from small random weights.
      [last] when is_number(last) -> true
      _ -> false
    end
  end

  # A mean that falls little may only be leaving its first steps behind: then the validation
  # loss, taken at the end of the epochs, falls as well.
  defp follows?(%{epochs: epochs}) do
    case Enum.take(epochs, -2) do
      [{_, before, v0}, {_, last, v1}] when is_number(v0) and is_number(v1) ->
        last < 0.9 * before or v1 < v0 - 0.02 * abs(v0)

      _ ->
        true
    end
  end

  defp dead(%{relus: nil} = state, _, _), do: state
  defp dead(state, nil, _), do: state

  defp dead(%{relus: {layers, measure}} = state, params, where) do
    found =
      params
      |> measure.(state.samples)
      |> Enum.zip(layers)
      |> Enum.map(fn {a, %{name: name}} -> {length(a.dead) / a.units, name, a} end)
      |> Enum.filter(fn {share, _, _} -> share > 0 and share >= state.dead / 2 end)

    # Of many, those that lost the most.
    {told, rest} =
      if length(found) > 5,
        do: found |> Enum.sort_by(&elem(&1, 0), :desc) |> Enum.split(4),
        else: {found, []}

    detail =
      Enum.map_join(told, ", ", fn {share, name, a} ->
        "#{name} #{length(a.dead)}/#{a.units} (#{round(100 * share)}%)"
      end) <> if(rest == [], do: "", else: " and #{length(rest)} more layers")

    rows = Tycho.Inputs.rows(state.samples)
    of = if rows < state.rows, do: " (evenly spaced, of the #{state.rows} given)", else: ""

    zero =
      if rows < @few,
        do:
          "output zero on #{if rows == 1, do: "the only row", else: "all the #{rows} rows"} of inputs. Those are few: a neuron that fires now and then looks dead on them. Give more to tell.",
        else:
          "output zero on every one of the #{rows} rows of inputs#{of}, and no longer learn from them."

    cond do
      found == [] ->
        state |> resolve("dead") |> resolve("some_dead")

      rows >= @few and Enum.any?(found, fn {share, _, _} -> share >= state.dead end) ->
        state
        |> resolve("some_dead")
        |> raise_alert(
          "dead",
          "warning",
          where,
          "Dead ReLU neurons",
          "#{detail} #{zero}",
          "Usually a learning rate that is too high pushed them there. Lower it, or use leaky_relu / gelu, or a different initialization."
        )

      true ->
        state
        |> resolve("dead")
        |> raise_alert(
          "some_dead",
          "info",
          where,
          if(rows < @few,
            do: "Some ReLU neurons may be dead",
            else: "Some ReLU neurons are dead"
          ),
          "#{detail} #{zero}",
          "Fine if the count stays there: the layer works as a narrower one. If it keeps going up, lower the learning rate, or use leaky_relu / gelu."
        )
    end
  rescue
    # The weights of another model.
    _ -> state
  end

  ## Alerts

  defp raise_alert(state, id, level, where, title, detail, hint) do
    hint = Tycho.Python.advice(hint, state.language)

    alert =
      case state.alerts[id] do
        nil ->
          %{
            id: id,
            level: level,
            title: title,
            detail: detail,
            hint: hint,
            since: where,
            last: where,
            count: 1,
            active: true,
            order: map_size(state.alerts)
          }

        a ->
          # What went away and came back is there since it came back.
          {since, count} = if a.active, do: {a.since, a.count}, else: {where, 0}

          %{
            a
            | level: level,
              title: title,
              detail: detail,
              hint: hint,
              since: since,
              last: where,
              count: count + 1,
              active: true
          }
      end

    %{state | alerts: Map.put(state.alerts, id, alert)}
  end

  # Of what never was a problem.
  defp forget(state, id), do: %{state | alerts: Map.delete(state.alerts, id)}

  defp resolve(state, id) do
    case state.alerts[id] do
      %{active: true} = a -> %{state | alerts: Map.put(state.alerts, id, %{a | active: false})}
      _ -> state
    end
  end

  ## Helpers

  defp layers_text(state, hit, names),
    do: Tycho.Blocks.describe(hit, Tycho.Blocks.group(names, state.group))

  defp values_text(hit, values, format) when length(hit) <= 6,
    do: hit |> Enum.map(&format.(values[&1])) |> Enum.join(", ")

  defp values_text(hit, values, format) do
    finite = hit |> Enum.map(&values[&1]) |> Enum.filter(&finite?/1)
    if finite == [], do: "not finite", else: "up to #{format.(Enum.max(finite))}"
  end

  defp stringify(m) do
    Map.new(m, fn
      {k, %Nx.Tensor{shape: {}} = t} -> {to_string(k), Nx.to_number(t)}
      {k, v} -> {to_string(k), v}
    end)
  end

  defp finite?(v) when is_number(v), do: true
  defp finite?(_), do: false

  defp num(v) when is_number(v), do: v
  defp num(_), do: nil

  defp norm(%Nx.Tensor{} = t), do: Tycho.Linalg.norm(t)

  defp median(list) do
    sorted = Enum.sort(list)
    Enum.at(sorted, div(length(sorted), 2))
  end

  defp mean(list), do: Enum.sum(list) / length(list)

  defp mean_sd(list) do
    mean = mean(list)
    sd = :math.sqrt(Enum.reduce(list, 0.0, &(&2 + (&1 - mean) ** 2)) / length(list))
    {mean, sd}
  end

  # 99.96% is not 100.0%.
  defp pct(v) when v > 0.99 and v < 1, do: "#{min(Float.round(v * 100.0, 2), 99.99)}%"
  defp pct(v), do: "#{Float.round(v * 100.0, 1)}%"

  defp rise(times) when times >= 100, do: "#{fmt(times)} times it"
  defp rise(times), do: "+#{round((times - 1) * 100)}%"

  defp change(ratio) when ratio >= 100, do: "#{fmt(ratio)} times their size"
  defp change(ratio), do: "#{round(ratio * 100)}%"

  defp fmt(v) when v == 0, do: "0"

  defp fmt(v) when is_float(v) and abs(v) >= 1000,
    do: :erlang.float_to_binary(v, [{:scientific, 2}])

  defp fmt(v) when is_float(v) and abs(v) < 0.001 and v != 0,
    do: :erlang.float_to_binary(v, [{:scientific, 2}])

  defp fmt(v) when is_float(v), do: :erlang.float_to_binary(v, decimals: 4)
  defp fmt(v), do: to_string(v)
end
