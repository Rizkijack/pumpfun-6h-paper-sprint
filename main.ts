// Pump.fun paper-replay bot: a cheap guardrail basket first, then selective
// late-curve positions sized against each mint's real SOL reserve.
//
// The harness replays one 6-hour window of bonding-curve events. Every slot it
// sends the events of that slot in a batch, with the account as the previously
// decided orders resolved, and the bot answers with at most a handful of
// orders. The score is net PnL, and an entry only ranks with the field when it
// round-trips at least 0.01 SOL on 20 or more coins without a 50% drawdown:
//
//   * basket: while fewer than TARGET coins have a completed round trip, take
//     small quick trades on coins that already carry a real reserve, so the
//     guardrail is met early at a tiny cost;
//   * tail: the only place the replay's own numbers showed a positive pocket
//     is the last stretch before migration, where a coin's real reserve is
//     large and its price moves slowly; there a wide trailing exit can keep a
//     run's upside without paying the two-slot fill latency on every wiggle;
//   * everything else stays in cash: the median coin of a window ends below
//     its first trade, so a bot that trades every signal pays for everyone
//     else's mean reversion.
//
// Every decision is a pure function of the harness messages: no clock, no
// randomness, no environment reads. Two executions of the same window agree
// line by line.

import { runBot, LAMPORTS_PER_SOL } from './vendor/makefun-bot.ts';
import type { Batch, BotState, Curve, OrderInput } from './vendor/makefun-bot.ts';

/** Tunables. Lamport figures are bigint because the harness speaks u64. */
const CFG = {
  /** Completed round trips wanted before the basket stops: the guardrail asks 20. */
  basketTarget: 24,
  /** Basket ticket; the 1% real-reserve cap may lower it. */
  basketBuy: 20_000_000n,
  /** Basket exit: fast, the position is only there to make a round trip. */
  basketTrailBps: 900,
  basketStopBps: 1_500,
  /** Basket coins must carry this real reserve so the cap allows the ticket. */
  basketMinReal: 3n * LAMPORTS_PER_SOL,
  /** No basket trades on coins already near migration: the tail owns those. */
  basketMaxReal: 55n * LAMPORTS_PER_SOL,
  /** At most this many basket positions at once, leaving room for the tail. */
  basketSlots: 3,

  /** The tail: real reserve high enough that migration is plausible. */
  tailMinReal: 62n * LAMPORTS_PER_SOL,
  /** Tail ticket, still under 1% of the reserve at that band. */
  tailBuy: 100_000_000n,
  /** Wide trail: the last leg of a curve is slow and its upside is the migration. */
  tailTrailBps: 3_200,
  tailStopBps: 2_800,
  /** Adds on a winner that keeps making highs with a grown reserve. */
  maxAdds: 2,
  addLamports: 80_000_000n,
  addTriggerBps: 2_200,
  addRealFactor: 1.5,
  /** Total committed to one mint across entry and adds. */
  maxPerMint: 500_000_000n,

  /** Concurrent positions at once (the harness's cap here is 5). */
  maxPositions: 5,
  /** Tail positions at once: keep a few slots for the guardrail basket. */
  maxTail: 3,
  /** Smallest order that pays for its own transaction fee. */
  minOrder: 15_000_000n,
  /** Buys per reply, so a full exit always fits in the same batch. */
  maxBuys: 3,
  /** Trades of history a coin needs before the basket looks at it. */
  minTrades: 2,
};

type PositionClass = 'basket' | 'tail';

interface Track {
  /** Slow EMA of the curve price: the trend reference. */
  slow: number;
  /** TradeEvents folded in. */
  trades: number;
  /** Recent prices, newest last, to avoid buying a spike's top. */
  ring: number[];
  /** Highest price seen since the current position opened (0 while flat). */
  peak: number;
  /** Price at entry, for the hard stop. */
  entryPrice: number;
  /** Which rule manages the open position. */
  cls: PositionClass | null;
  /** Adds sent and the price/reserve they were sent at. */
  adds: number;
  lastAddPrice: number;
  lastAddReal: number;
  /** This mint already had its one entry: the guardrail wants distinct coins. */
  entered: boolean;
}

const tracks = new Map<string, Track>();
/** Mints with a buy of at least the guardrail's 0.01 SOL sent. */
const bought = new Set<string>();
/** Mints whose round trip is counted. */
const counted = new Set<string>();

/** Curve price in lamports per token unit, as a float: reserves are small u64s. */
function priceOf(c: Curve): number {
  const tokens = Number(c.virtual_token_reserves);
  return tokens > 0 ? Number(c.virtual_quote_reserves) / tokens : 0;
}

function trackOf(mint: string, price: number): Track {
  let t = tracks.get(mint);
  if (t === undefined) {
    t = { slow: price, trades: 0, ring: [], peak: 0, entryPrice: 0, cls: null, adds: 0, lastAddPrice: 0, lastAddReal: 0, entered: false };
    tracks.set(mint, t);
  }
  return t;
}

/** One of our orders on this mint, of this side, still waiting for its fill. */
function pendingOn(state: BotState, mint: string, side: 'buy' | 'sell'): boolean {
  for (const p of state.pending.values()) {
    if (p.order.mint === mint && p.order.side === side) return true;
  }
  return false;
}

function minBig(...values: bigint[]): bigint {
  let m = values[0];
  for (const v of values) if (v < m) m = v;
  return m;
}

/** Lamports spent on a mint across the position the account reports. */
function exposureOn(state: BotState, mint: string): bigint {
  const held = state.positions.get(mint);
  return held === undefined ? 0n : held.cost_lamports;
}

/** Open positions the tail rule manages. */
function tailCount(state: BotState): number {
  let n = 0;
  for (const mint of state.positions.keys()) {
    const t = tracks.get(mint);
    if (t !== undefined && t.cls === 'tail') n += 1;
  }
  return n;
}

function onBatch(state: BotState, batch: Batch): OrderInput[] {
  const orders: OrderInput[] = [];

  // 1. Fold this slot's trades into the per-mint tracks.
  const touched: string[] = [];
  for (const e of batch.events) {
    if (e.event !== 'TradeEvent') continue;
    const c = state.curves.get(e.mint);
    if (c === undefined) continue;
    const p = priceOf(c);
    const t = trackOf(e.mint, p);
    // Fast enough to notice a turn, slow enough to ignore one odd print.
    t.slow = t.slow * 0.97 + p * 0.03;
    t.trades += 1;
    t.ring.push(p);
    if (t.ring.length > 10) t.ring.shift();
    touched.push(e.mint);
  }

  // 2. Manage what is held: update the peak, leave on the trail or the stop.
  for (const [mint, held] of state.positions) {
    const c = state.curves.get(mint);
    if (c === undefined || c.complete) continue;
    const p = priceOf(c);
    const t = trackOf(mint, p);
    if (t.peak === 0) {
      t.peak = p;
      if (t.entryPrice === 0) t.entryPrice = p;
      if (t.cls === null) t.cls = 'tail';
    }
    t.peak = Math.max(t.peak, p);
    if (held.token_amount <= 0n || pendingOn(state, mint, 'sell')) continue;
    const trail = t.cls === 'basket' ? CFG.basketTrailBps : CFG.tailTrailBps;
    const stop = t.cls === 'basket' ? CFG.basketStopBps : CFG.tailStopBps;
    const trailing = p * 10_000 <= t.peak * (10_000 - trail);
    const stopped = t.entryPrice > 0 && p * 10_000 <= t.entryPrice * (10_000 - stop);
    if (trailing || stopped) {
      // Full exit: a partial sell pays the transaction fee again later.
      orders.push({ side: 'sell', mint, token_amount: held.token_amount, max_slippage_bps: 2_000 });
      if (bought.has(mint) && !counted.has(mint)) counted.add(mint);
      t.cls = null;
      t.peak = 0;
      t.entryPrice = 0;
    }
  }

  // 3. Entries and adds, most room first, only on mints that just traded.
  let buys = 0;
  const seen = new Set<string>();
  for (const mint of touched) {
    if (seen.has(mint)) continue;
    seen.add(mint);
    const c = state.curves.get(mint);
    if (c === undefined || c.complete) continue;
    const p = priceOf(c);
    const t = trackOf(mint, p);
    const real = c.real_quote_reserves;
    const cap = state.maxBuyLamports(mint);
    const held = state.positions.get(mint);
    const committed = state.committedPositionCount();
    const afford = state.freeCashLamports() - state.txFeeLamports();

    if (held !== undefined) {
      // Add: only a tail winner that made a new high on a grown reserve.
      if (
        t.cls === 'tail' &&
        t.adds < CFG.maxAdds &&
        !pendingOn(state, mint, 'buy') &&
        buys < CFG.maxBuys &&
        p >= t.lastAddPrice * (1 + CFG.addTriggerBps / 10_000) &&
        Number(real) >= t.lastAddReal * CFG.addRealFactor &&
        exposureOn(state, mint) < CFG.maxPerMint
      ) {
        const want = minBig(cap, CFG.addLamports, CFG.maxPerMint - exposureOn(state, mint));
        const size = minBig(want, afford > 0n ? afford : 0n);
        if (size >= CFG.minOrder) {
          orders.push({ side: 'buy', mint, quote_lamports: size, max_slippage_bps: 1_500 });
          t.adds += 1;
          t.lastAddPrice = p;
          t.lastAddReal = Number(real);
          buys += 1;
        }
      }
      continue;
    }

    if (buys >= CFG.maxBuys || committed >= CFG.maxPositions) continue;
    if (t.entered || t.trades < CFG.minTrades) continue;

    // The tail first: high reserve, wide trail, hold the migration upside.
    if (real >= CFG.tailMinReal && tailCount(state) < CFG.maxTail) {
      const want = minBig(cap, CFG.tailBuy);
      const size = minBig(want, afford > 0n ? afford : 0n);
      if (size >= CFG.minOrder) {
        orders.push({ side: 'buy', mint, quote_lamports: size, max_slippage_bps: 1_500 });
        t.entered = true;
        t.cls = 'tail';
        t.peak = p;
        t.entryPrice = p;
        t.lastAddPrice = p;
        t.lastAddReal = Number(real);
        t.adds = 0;
        if (size >= 10_000_000n) bought.add(mint);
        buys += 1;
        continue;
      }
    }

    // The basket: a small quick trade that counts toward the guardrail.
    if (counted.size >= CFG.basketTarget || committed >= CFG.basketSlots) continue;
    if (real < CFG.basketMinReal || real >= CFG.basketMaxReal) continue;
    // Buy a pullback inside the trend, never the spike itself: the fill is two
    // slots after the decision, so chasing a fresh high pays the top.
    const localMax = Math.max(...t.ring);
    if (p > localMax * 0.97 || p < t.slow) continue;
    const size = minBig(minBig(cap, CFG.basketBuy), afford > 0n ? afford : 0n);
    if (size < CFG.minOrder) continue;
    orders.push({ side: 'buy', mint, quote_lamports: size, max_slippage_bps: 1_500 });
    t.entered = true;
    t.cls = 'basket';
    t.peak = p;
    t.entryPrice = p;
    if (size >= 10_000_000n) bought.add(mint);
    buys += 1;
  }

  return orders;
}

function onDone(): void {
  // The harness flattens every position itself; nothing to send.
}

await runBot({ onBatch, onDone });
