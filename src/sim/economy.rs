//! A real economic layer for the civilization simulation.
//!
//! The old tribe model converted abstract "materials" into food and goods with
//! fixed fractions. This module replaces the most important of those
//! conversions with explicit items, recipes, inventories, firms, markets,
//! money and trade routes. All money is integer cents so every transaction is
//! exact and a ledger invariant can be checked in tests.
//!
//! The module is deliberately self-contained: the simulation owns one
//! [`Economy`], feeds it a lightweight [`TribeEconomyInput`] per village, and
//! reads back prices, crafted goods and market events. Nothing here mutates
//! the planet or the renderer.

use crate::sim::defs;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, VecDeque};

/// Money is stored in integer cents. 100 cents make one unit of wealth.
pub type Money = i64;
pub const COIN: Money = 100;

pub fn money_from_units(units: f32) -> Money {
    if !units.is_finite() {
        return 0;
    }
    (units.max(0.0) * 100.0).round() as Money
}

pub fn money_to_units(money: Money) -> f32 {
    money as f32 / 100.0
}

// ---------------------------------------------------------------------------
// Items
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItemId(pub u16);

pub const ITEM_FOOD: ItemId = ItemId(0);
pub const ITEM_WOOD: ItemId = ItemId(1);
pub const ITEM_ORE: ItemId = ItemId(2);
pub const ITEM_GOODS: ItemId = ItemId(3);
pub const ITEM_TOOLS: ItemId = ItemId(4);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemClass {
    Food,
    RawMaterial,
    Manufactured,
    Capital,
}

impl ItemClass {
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "food" => Some(ItemClass::Food),
            "raw_material" => Some(ItemClass::RawMaterial),
            "manufactured" => Some(ItemClass::Manufactured),
            "capital" => Some(ItemClass::Capital),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ItemDef {
    pub id: ItemId,
    pub name: String,
    pub class: ItemClass,
    /// Long-run average price in wealth units.
    pub base_price: f32,
    /// Food spoils; manufactured goods do not.
    pub perishable: bool,
}

#[derive(Clone, Debug)]
pub struct ItemRegistry {
    defs: Vec<ItemDef>,
}

impl Default for ItemRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ItemRegistry {
    /// Build the registry from the validated content pack in [`defs`].
    pub fn new() -> Self {
        Self::from_content(defs::content())
    }

    /// Build the registry from any validated [`defs::ContentDb`].
    ///
    /// This is the same construction path used by [`Self::new`]; tests and
    /// tools can load a pack set explicitly without installing it globally.
    pub fn from_content(content: &defs::ContentDb) -> Self {
        let defs = content
            .goods
            .entries()
            .iter()
            .map(|good| ItemDef {
                id: ItemId(good.id),
                name: good.name.clone(),
                class: ItemClass::from_key(&good.class).unwrap_or(ItemClass::RawMaterial),
                base_price: good.base_price,
                perishable: good.perishable,
            })
            .collect();
        Self { defs }
    }

    pub fn def(&self, id: ItemId) -> Option<&ItemDef> {
        self.defs.iter().find(|d| d.id == id)
    }

    pub fn get(&self, id: ItemId) -> &ItemDef {
        self.def(id).unwrap_or(&self.defs[0])
    }

    pub fn iter(&self) -> impl Iterator<Item = &ItemDef> {
        self.defs.iter()
    }

    pub fn len(&self) -> usize {
        self.defs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    pub fn base_price(&self, id: ItemId) -> f32 {
        self.get(id).base_price
    }
}

// ---------------------------------------------------------------------------
// Inventories
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Inventory {
    pub capacity: f32,
    amounts: BTreeMap<ItemId, f32>,
}

impl Default for Inventory {
    fn default() -> Self {
        Self::new(f32::INFINITY)
    }
}

impl Inventory {
    pub fn new(capacity: f32) -> Self {
        Self {
            capacity: capacity.max(0.0),
            amounts: BTreeMap::new(),
        }
    }

    pub fn amount(&self, item: ItemId) -> f32 {
        self.amounts.get(&item).copied().unwrap_or(0.0)
    }

    pub fn total(&self) -> f32 {
        self.amounts.values().sum()
    }

    /// Add up to `qty`; returns how much actually fit.
    pub fn add(&mut self, item: ItemId, qty: f32) -> f32 {
        if !qty.is_finite() || qty <= 0.0 {
            return 0.0;
        }
        let used: f32 = self.amounts.values().sum();
        let accepted = qty.min((self.capacity - used).max(0.0));
        if accepted > 0.0 {
            *self.amounts.entry(item).or_insert(0.0) += accepted;
        }
        accepted
    }

    /// Remove up to `qty`; returns how much was removed.
    pub fn take(&mut self, item: ItemId, qty: f32) -> f32 {
        if !qty.is_finite() || qty <= 0.0 {
            return 0.0;
        }
        let available = self.amount(item);
        let removed = available.min(qty);
        if removed > 0.0 {
            let left = available - removed;
            if left <= 1e-4 {
                self.amounts.remove(&item);
            } else {
                self.amounts.insert(item, left);
            }
        }
        removed
    }

    pub fn has(&self, item: ItemId, qty: f32) -> bool {
        self.amount(item) + 1e-4 >= qty
    }

    pub fn is_empty(&self) -> bool {
        self.amounts.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (ItemId, f32)> + '_ {
        self.amounts.iter().map(|(k, v)| (*k, *v))
    }
}

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------

/// Identifies a recipe. The value is the recipe's deterministic position in
/// `assets/data/recipes.json`. The named constants below cover the recipes the
/// engine currently wires into firms and farm/workshop production.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecipeId(pub u16);

#[allow(non_upper_case_globals)]
impl RecipeId {
    pub const GrowFood: Self = Self(0);
    pub const CutWood: Self = Self(1);
    pub const MineOre: Self = Self(2);
    pub const CraftGoods: Self = Self(3);
    pub const MakeTools: Self = Self(4);
}

#[derive(Clone, Debug)]
pub struct Recipe {
    pub id: RecipeId,
    pub name: String,
    pub output: ItemId,
    pub output_qty: f32,
    pub inputs: Vec<(ItemId, f32)>,
    pub labor_days: f32,
}

impl Recipe {
    pub fn max_batches(&self, inventory: &Inventory, labor_days: f32) -> f32 {
        if self.labor_days <= 0.0 {
            return 0.0;
        }
        let mut batches = (labor_days / self.labor_days).max(0.0);
        for (item, per_batch) in &self.inputs {
            if *per_batch > 0.0 {
                batches = batches.min(inventory.amount(*item) / per_batch);
            }
        }
        batches.max(0.0)
    }

    /// Consume inputs and deposit output. Returns units of output produced.
    pub fn execute(&self, inventory: &mut Inventory, batches: f32) -> f32 {
        if !batches.is_finite() || batches <= 0.0 {
            return 0.0;
        }
        for (item, per_batch) in &self.inputs {
            let need = per_batch * batches;
            if !inventory.has(*item, need) {
                return 0.0;
            }
        }
        for (item, per_batch) in &self.inputs {
            inventory.take(*item, per_batch * batches);
        }
        inventory.add(self.output, self.output_qty * batches)
    }
}

pub fn default_recipes() -> Vec<Recipe> {
    default_recipes_from(defs::content())
}

/// Build the production recipe table from a specific validated content pack.
///
/// [`default_recipes`] is the runtime wrapper around this function, so a pack
/// loaded explicitly by a test or tool uses the exact same conversion.
pub fn default_recipes_from(content: &defs::ContentDb) -> Vec<Recipe> {
    content
        .recipes
        .entries()
        .iter()
        .map(|recipe| {
            let inputs = recipe
                .inputs
                .iter()
                .filter_map(|input| {
                    content
                        .goods
                        .id_of(&input.good)
                        .map(|id| (ItemId(id), input.qty))
                })
                .collect();
            Recipe {
                id: RecipeId(recipe.id),
                name: recipe.name.clone(),
                output: ItemId(content.goods.id_of(&recipe.output).unwrap_or(0)),
                output_qty: recipe.output_qty,
                inputs,
                labor_days: recipe.labor_days,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Ledger / money
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccountId {
    Treasury(u32),
    Firm(u32),
    Being(u64),
    Household(u32),
    /// Commercial bank of a tribe. Holds reserves and interest income. Loans
    /// create deposits, so the bank is the counterparty for firm credit.
    Bank(u32),
}

/// Where newly issued money came from. Every mint must name a source so the
/// ledger can prove that no supply appeared without an accounting origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MintSource {
    /// Explicit external issuance (scenario setup, imports, legacy saves).
    Issuance,
    /// Commercial bank credit creation.
    Credit,
    /// Taxes credited into a treasury.
    Tax,
    /// Paid-in capital when a firm is founded.
    Endowment,
    /// Direct household grants (subsistence support, relief).
    Household,
    /// Treasury-funded public works or subsidies.
    Public,
}

impl MintSource {
    pub const ALL: [MintSource; 6] = [
        MintSource::Issuance,
        MintSource::Credit,
        MintSource::Tax,
        MintSource::Endowment,
        MintSource::Household,
        MintSource::Public,
    ];

    pub fn key(self) -> &'static str {
        match self {
            MintSource::Issuance => "issuance",
            MintSource::Credit => "credit",
            MintSource::Tax => "tax",
            MintSource::Endowment => "endowment",
            MintSource::Household => "household",
            MintSource::Public => "public",
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            MintSource::Issuance => 0,
            MintSource::Credit => 1,
            MintSource::Tax => 2,
            MintSource::Endowment => 3,
            MintSource::Household => 4,
            MintSource::Public => 5,
        }
    }

    pub fn from_u8(tag: u8) -> Option<Self> {
        Self::ALL.get(tag as usize).copied()
    }
}

/// Double-entry-ish ledger. Transfers can never create money; only explicit
/// mint/burn operations change the issued supply, and every mint records the
/// source that authorised it.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    pub(crate) accounts: BTreeMap<AccountId, Money>,
    pub(crate) minted: Money,
    pub(crate) burned: Money,
    pub(crate) issued_by: BTreeMap<MintSource, Money>,
}

impl Ledger {
    pub fn open(&mut self, account: AccountId) {
        self.accounts.entry(account).or_insert(0);
    }

    pub fn balance(&self, account: AccountId) -> Money {
        self.accounts.get(&account).copied().unwrap_or(0)
    }

    /// Issue money with an explicit source. Callers that cannot name a source
    /// must use `MintSource::Issuance` and will show up in the audit.
    pub fn mint_from(&mut self, account: AccountId, amount: Money, source: MintSource) -> Money {
        let amount = amount.max(0);
        if amount == 0 {
            return 0;
        }
        self.open(account);
        *self.accounts.get_mut(&account).unwrap() += amount;
        self.minted += amount;
        *self.issued_by.entry(source).or_insert(0) += amount;
        amount
    }

    pub fn mint(&mut self, account: AccountId, amount: Money) -> Money {
        self.mint_from(account, amount, MintSource::Issuance)
    }

    pub fn burn(&mut self, account: AccountId, amount: Money) -> Money {
        let available = self.balance(account);
        let amount = amount.max(0).min(available);
        if amount == 0 {
            return 0;
        }
        *self.accounts.get_mut(&account).unwrap() -= amount;
        self.burned += amount;
        amount
    }

    /// Move money between accounts. Returns the amount actually moved; the
    /// caller can therefore detect a partial payment.
    pub fn transfer(&mut self, from: AccountId, to: AccountId, amount: Money) -> Money {
        if from == to {
            return 0;
        }
        let available = self.balance(from);
        let amount = amount.max(0).min(available);
        if amount == 0 {
            return 0;
        }
        self.open(to);
        *self.accounts.get_mut(&from).unwrap() -= amount;
        *self.accounts.get_mut(&to).unwrap() += amount;
        amount
    }

    pub fn total(&self) -> Money {
        self.accounts.values().sum()
    }

    pub fn issued(&self) -> Money {
        self.minted - self.burned
    }

    pub fn minted(&self) -> Money {
        self.minted
    }

    pub fn burned(&self) -> Money {
        self.burned
    }

    /// The conservation invariant: account balances are exactly the money that
    /// was minted and not burned.
    pub fn check(&self) -> bool {
        self.total() == self.issued()
    }

    /// Full audit: conservation plus proof that every minted cent is attributed
    /// to a named source. This is the invariant the simulation asserts on every
    /// step.
    pub fn audit(&self) -> bool {
        self.check()
            && self.issued_by.values().copied().sum::<Money>() == self.minted
            && self.issued_by.values().all(|v| *v >= 0)
    }

    pub fn source_total(&self, source: MintSource) -> Money {
        self.issued_by.get(&source).copied().unwrap_or(0)
    }

    pub fn sources(&self) -> impl Iterator<Item = (MintSource, Money)> + '_ {
        self.issued_by.iter().map(|(k, v)| (*k, *v))
    }

    pub fn accounts(&self) -> impl Iterator<Item = (AccountId, Money)> + '_ {
        self.accounts.iter().map(|(k, v)| (*k, *v))
    }

    /// Restore persisted account balances exactly. Used by world save; the
    /// resulting ledger still satisfies `total() == issued()`.
    pub(crate) fn import_accounts(&mut self, balances: &[(AccountId, Money)]) {
        self.accounts.clear();
        self.minted = 0;
        self.burned = 0;
        self.issued_by.clear();
        for &(account, balance) in balances {
            if balance > 0 {
                self.mint(account, balance);
            } else {
                self.open(account);
            }
        }
    }

    /// Restore a persisted ledger exactly, including mint sourcing.
    pub(crate) fn restore(
        &mut self,
        accounts: BTreeMap<AccountId, Money>,
        minted: Money,
        burned: Money,
        issued_by: BTreeMap<MintSource, Money>,
    ) {
        self.accounts = accounts;
        self.minted = minted;
        self.burned = burned;
        self.issued_by = issued_by;
        if self.issued_by.values().copied().sum::<Money>() != self.minted {
            // A legacy or corrupt source table is collapsed into explicit
            // issuance rather than inventing a hidden origin.
            self.issued_by.clear();
            if self.minted > 0 {
                self.issued_by.insert(MintSource::Issuance, self.minted);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prices and markets
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PriceBook {
    pub item: ItemId,
    pub base_price: f32,
    pub price: f32,
    pub last_price: f32,
    /// Units offered during the current pricing window.
    pub supply: f32,
    /// Units demanded during the current pricing window.
    pub demand: f32,
    pub volume: f32,
    pub trades: u64,
    /// Smoothed unmet-demand pressure, 0 = cleared, 1 = severe shortage.
    pub shortage: f32,
    /// Smoothed unsold-supply pressure, 0 = cleared, 1 = severe glut.
    pub glut: f32,
    /// Last known cash cost of producing one unit (wages + inputs).
    pub unit_cost: f32,
    /// Per-day price change from the last pricing step.
    pub inflation: f32,
}

impl PriceBook {
    pub fn new(item: ItemId, base_price: f32) -> Self {
        let base = base_price.max(0.05);
        Self {
            item,
            base_price: base,
            price: base,
            last_price: base,
            supply: 0.0,
            demand: 0.0,
            volume: 0.0,
            trades: 0,
            shortage: 0.0,
            glut: 0.0,
            unit_cost: 0.0,
            inflation: 0.0,
        }
    }

    pub fn record_supply(&mut self, qty: f32) {
        if qty.is_finite() && qty > 0.0 {
            self.supply += qty;
        }
    }

    pub fn record_demand(&mut self, qty: f32) {
        if qty.is_finite() && qty > 0.0 {
            self.demand += qty;
        }
    }

    /// Excess demand raises the price; excess supply lowers it. Prices are
    /// sticky (at most 18% per day) and mean-revert when the market clears.
    /// `unit_cost` is the real cash cost of one produced unit: when it is
    /// known, the price is pulled toward a cost-recovering level, so wages and
    /// input prices genuinely pass through into output prices.
    pub fn step(&mut self, dt_days: f32) -> f32 {
        self.step_with_cost(dt_days, 0.0)
    }

    pub fn step_with_cost(&mut self, dt_days: f32, unit_cost: f32) -> f32 {
        let dt = dt_days.clamp(0.0, 4.0);
        if dt <= 0.0 {
            return self.price;
        }
        let old = self.price;
        let liquidity = self.supply + self.demand + 2.0;
        let imbalance = ((self.demand - self.supply) / liquidity).clamp(-1.0, 1.0);
        let mut target = self.base_price * (1.0 + imbalance * 1.6);
        if unit_cost.is_finite() && unit_cost > 0.0 {
            self.unit_cost = unit_cost;
            // A producer needs a margin over cash cost; blend the market
            // clearing level with a cost-recovering level.
            let cost_target = (unit_cost * 1.12).min(self.base_price * 5.0);
            target = target * 0.65 + cost_target * 0.35;
        }
        target = target.clamp(self.base_price * 0.25, self.base_price * 5.0);
        let mut next = old + (target - old) * (0.30 * dt).clamp(0.0, 1.0);
        if imbalance.abs() < 0.08 {
            next += (self.base_price - next) * (0.10 * dt).min(1.0);
        }
        let max_delta = old * 0.18 * dt;
        next = old + (next - old).clamp(-max_delta, max_delta);
        // In a clearing market, prices cannot stay far below cash cost: that
        // would make every producer insolvent. In a glut they can, which is
        // exactly how losses and bankruptcy emerge.
        if self.unit_cost > 0.0 && imbalance > -0.25 {
            next = next.max(self.unit_cost * 1.02);
        }
        self.price = next.max(0.05);
        self.last_price = old;
        self.inflation = (self.price - old) / old.max(1e-4) / dt;

        // Shortage/glut readings are smoothed so one noisy day does not flip
        // a whole supply chain.
        let short_target = if self.demand > self.supply * 1.25 {
            (1.0 - self.supply / self.demand.max(1e-4)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let glut_target = if self.supply > self.demand * 1.25 {
            (1.0 - self.demand / self.supply.max(1e-4)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let blend = (0.45 * dt).clamp(0.0, 1.0);
        self.shortage += (short_target - self.shortage) * blend;
        self.glut += (glut_target - self.glut) * blend;

        let decay = (1.0 - 0.85 * dt).max(0.0);
        self.supply *= decay;
        self.demand *= decay;
        self.price
    }

    pub fn buy_price(&self) -> f32 {
        self.price * 1.04
    }

    pub fn sell_price(&self) -> f32 {
        self.price * 0.96
    }

    pub fn is_stressed(&self) -> bool {
        self.price > self.base_price * 1.45 || self.price < self.base_price * 0.55
    }
}

#[derive(Clone, Debug)]
pub struct Market {
    pub tribe_id: u32,
    pub books: BTreeMap<ItemId, PriceBook>,
    /// Merchant stock physically held at the market.
    pub stock: Inventory,
    /// Sales tax rate applied to purchases.
    pub sales_tax: f32,
}

impl Market {
    pub fn new(tribe_id: u32, registry: &ItemRegistry, sales_tax: f32) -> Self {
        let mut books = BTreeMap::new();
        for def in registry.iter() {
            books.insert(def.id, PriceBook::new(def.id, def.base_price));
        }
        Self {
            tribe_id,
            books,
            stock: Inventory::new(50_000.0),
            sales_tax: sales_tax.clamp(0.0, 0.5),
        }
    }

    pub fn book(&self, item: ItemId) -> Option<&PriceBook> {
        self.books.get(&item)
    }

    pub fn book_mut(&mut self, item: ItemId) -> Option<&mut PriceBook> {
        self.books.get_mut(&item)
    }

    pub fn price(&self, item: ItemId) -> f32 {
        self.books.get(&item).map(|b| b.price).unwrap_or(1.0)
    }

    pub fn record_supply(&mut self, item: ItemId, qty: f32) {
        if let Some(b) = self.books.get_mut(&item) {
            b.record_supply(qty);
        }
    }

    pub fn record_demand(&mut self, item: ItemId, qty: f32) {
        if let Some(b) = self.books.get_mut(&item) {
            b.record_demand(qty);
        }
    }

    pub fn step(&mut self, dt_days: f32) -> Vec<(ItemId, f32, f32)> {
        self.step_with_costs(dt_days, &BTreeMap::new())
    }

    /// Move every price with both market clearing and known production costs.
    pub fn step_with_costs(
        &mut self,
        dt_days: f32,
        costs: &BTreeMap<ItemId, f32>,
    ) -> Vec<(ItemId, f32, f32)> {
        let mut moved = Vec::new();
        for (item, book) in self.books.iter_mut() {
            let before = book.price;
            let cost = costs.get(item).copied().unwrap_or(0.0);
            book.step_with_cost(dt_days, cost);
            if (book.price - before).abs() > 1e-4 {
                moved.push((*item, before, book.price));
            }
        }
        moved
    }

    pub fn sell_stock(&mut self, item: ItemId, qty: f32) -> f32 {
        let sold = self.stock.take(item, qty);
        if sold > 0.0 {
            if let Some(b) = self.books.get_mut(&item) {
                b.record_demand(sold);
                b.volume += sold;
                b.trades += 1;
            }
        }
        sold
    }
}

// ---------------------------------------------------------------------------
// Firms
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirmKind {
    Farm,
    LoggingCamp,
    Mine,
    Workshop,
    Toolworks,
}

impl FirmKind {
    pub fn recipe(self) -> RecipeId {
        match self {
            FirmKind::Farm => RecipeId::GrowFood,
            FirmKind::LoggingCamp => RecipeId::CutWood,
            FirmKind::Mine => RecipeId::MineOre,
            FirmKind::Workshop => RecipeId::CraftGoods,
            FirmKind::Toolworks => RecipeId::MakeTools,
        }
    }

    /// Category used when the economy auto-founds a firm for a recipe that is
    /// not one of the five built-in extractor/processor recipes.
    pub fn for_output_class(class: ItemClass) -> Self {
        match class {
            ItemClass::Food => FirmKind::Farm,
            ItemClass::RawMaterial => FirmKind::Mine,
            ItemClass::Capital => FirmKind::Toolworks,
            ItemClass::Manufactured => FirmKind::Workshop,
        }
    }
}

/// Who owns the residual profit and equity of a firm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirmOwner {
    /// The local household sector (worker/consumer cooperatives, families).
    Household(u32),
    /// A single proprietor, identified by their being id.
    Being(u64),
    /// A public enterprise; profits flow back to the treasury.
    State(u32),
}

impl FirmOwner {
    pub fn account(self) -> AccountId {
        match self {
            FirmOwner::Household(id) => AccountId::Household(id),
            FirmOwner::Being(id) => AccountId::Being(id),
            FirmOwner::State(id) => AccountId::Treasury(id),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Firm {
    pub id: u32,
    pub tribe_id: u32,
    pub kind: FirmKind,
    /// The recipe this firm actually runs. Usually derived from `kind`, but a
    /// data-pack recipe can be attached to any firm, which is how new JSON
    /// recipes become economically active without engine changes.
    pub recipe: RecipeId,
    pub owner: FirmOwner,
    pub inventory: Inventory,
    pub workers: u16,
    /// Cents per worker per day.
    pub wage: Money,
    pub productivity: f32,
    pub output_sold: f32,
    // -- capital, credit and profit -----------------------------------------
    /// Paid-in capital (collateral and book equity), in cents.
    pub capital: Money,
    /// Outstanding loan principal, in cents.
    pub debt: Money,
    /// Annualised interest rate on the current loan.
    pub loan_rate: f32,
    /// Days until the loan principal falls due. Negative means past due.
    pub loan_days_left: f32,
    /// Missed interest/principal payments, in cents.
    pub arrears: Money,
    /// Last settlement's operating profit (revenue - wages - inputs), cents.
    pub profit_last: Money,
    /// Last settlement's cash revenue, cents.
    pub revenue_last: Money,
    /// Last settlement's cash operating cost (gross payroll + inputs), cents.
    pub cost_last: Money,
    /// Fraction of labor capacity actually used in the last settlement.
    pub capacity_used: f32,
    /// Inputs were the binding constraint on production last period.
    pub input_short: bool,
    /// Consecutive loss-making settlements.
    pub loss_streak: u16,
    /// Set when the firm has been liquidated and removed from the market.
    pub bankrupt: bool,
    /// Owner equity: capital + retained cash - debt, in cents.
    pub equity: Money,
    /// Set when the last debt service triggered a write-off.
    pub last_default: bool,
}

impl Firm {
    pub fn new(id: u32, tribe_id: u32, kind: FirmKind, workers: u16, wage: Money) -> Self {
        Self::with_recipe(id, tribe_id, kind, kind.recipe(), workers, wage)
    }

    pub fn with_recipe(
        id: u32,
        tribe_id: u32,
        kind: FirmKind,
        recipe: RecipeId,
        workers: u16,
        wage: Money,
    ) -> Self {
        Self {
            id,
            tribe_id,
            kind,
            recipe,
            owner: FirmOwner::Household(tribe_id),
            inventory: Inventory::new(2_000.0),
            workers,
            wage: wage.max(0),
            productivity: 1.0,
            output_sold: 0.0,
            capital: 0,
            debt: 0,
            loan_rate: 0.0,
            loan_days_left: 0.0,
            arrears: 0,
            profit_last: 0,
            revenue_last: 0,
            cost_last: 0,
            capacity_used: 0.0,
            input_short: false,
            loss_streak: 0,
            bankrupt: false,
            equity: 0,
            last_default: false,
        }
    }

    pub fn produce(&mut self, recipe: &Recipe, dt_days: f32) -> f32 {
        let labor = self.workers as f32 * self.productivity.max(0.1) * dt_days.max(0.0);
        let batches = recipe.max_batches(&self.inventory, labor);
        recipe.execute(&mut self.inventory, batches)
    }

    pub fn payroll(&self, dt_days: f32) -> Money {
        (self.wage as f64 * self.workers as f64 * dt_days.max(0.0) as f64).round() as Money
    }

    /// Macro leverage: debt relative to paid-in capital. Used by the credit
    /// market to price risk, not to force an outcome.
    pub fn leverage(&self) -> f32 {
        if self.capital <= 0 {
            if self.debt <= 0 {
                0.0
            } else {
                4.0
            }
        } else {
            self.debt as f32 / self.capital as f32
        }
    }
}

/// A quote from the tribal credit market. Rates are annualised fractions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoanTerms {
    pub amount: Money,
    pub rate: f32,
    pub term_days: f32,
    pub risk: f32,
}

/// Result of servicing a firm's debt for one accounting period.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DebtService {
    pub interest_due: Money,
    pub interest_paid: Money,
    pub principal_paid: Money,
    pub defaulted: bool,
    pub written_off: Money,
}

/// Per-tribe credit market. The policy rate is a slow anchor; the lending rate
/// is an emergent premium over it driven by default risk and recent losses.
#[derive(Clone, Debug)]
pub struct CreditMarket {
    pub tribe_id: u32,
    /// Slow-moving policy/reference rate.
    pub base_rate: f32,
    /// Smoothed rate actually charged to borrowers.
    pub lending_rate: f32,
    pub credit_issued: Money,
    pub interest_earned: Money,
    pub written_off: Money,
    pub defaults: u64,
}

impl CreditMarket {
    pub fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            base_rate: 0.06,
            lending_rate: 0.08,
            credit_issued: 0,
            interest_earned: 0,
            written_off: 0,
            defaults: 0,
        }
    }

    /// Risk-based quote. A firm with high leverage, no cash or a history of
    /// arrears pays more; the tribal default record pushes the whole curve up.
    pub fn quote_rate(&self, risk: f32) -> f32 {
        let default_premium = (self.defaults as f32 * 0.002).min(0.10);
        (self.base_rate + risk.clamp(0.0, 1.0) * 0.40 + default_premium)
            .clamp(0.01, 0.75)
    }

    fn observe_default(&mut self, lost: Money) {
        self.defaults = self.defaults.saturating_add(1);
        self.written_off = self.written_off.saturating_add(lost.max(0));
        self.base_rate = (self.base_rate + 0.004).min(0.20);
    }
}

/// Snapshot used by the inspector/UI readouts and by tests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FirmSectorStats {
    pub firms: u32,
    pub workers: u32,
    pub capital: Money,
    pub debt: Money,
    pub equity: Money,
    pub cash: Money,
    pub profit_last: Money,
    pub wages_last: Money,
    pub output: f32,
    pub lending_rate: f32,
    pub defaults: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CreditReport {
    pub base_rate: f32,
    pub lending_rate: f32,
    pub credit_issued: Money,
    pub interest_earned: Money,
    pub written_off: Money,
    pub defaults: u64,
}

/// Detailed result of settling one firm for a period. Exposed so the UI and
/// tests can inspect the full wage/profit/tax/interest flow.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FirmSettlement {
    pub firm_id: u32,
    pub produced: f32,
    pub sold: f32,
    pub revenue: Money,
    pub input_cost: Money,
    pub wages_paid: Money,
    pub payroll_tax: Money,
    pub profit: Money,
    pub profit_tax: Money,
    pub dividend: Money,
    pub interest: Money,
    pub defaulted: bool,
    /// Batches the workforce could have run with full inputs.
    pub capacity: f32,
    /// Batches actually run.
    pub batches: f32,
    /// Inputs limited production this period.
    pub input_short: bool,
}


// ---------------------------------------------------------------------------
// Trade routes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TradeRoute {
    pub id: u32,
    pub from_tribe: u32,
    pub to_tribe: u32,
    pub item: ItemId,
    pub quantity: f32,
    pub unit_price: f32,
    pub days_left: f32,
    pub trips_left: u8,
    pub active: bool,
    /// Probability that part of the cargo is lost in transit.
    pub risk: f32,
    /// Import duty withheld from the payment by the destination treasury.
    pub tariff_rate: f32,
    /// Expected cash margin when the route was planned.
    pub expected_margin: Money,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RouteReport {
    pub route_id: u32,
    pub from_tribe: u32,
    pub to_tribe: u32,
    pub item: ItemId,
    pub quantity: f32,
    pub money: Money,
    pub completed: bool,
    /// Import duty retained by the destination treasury.
    pub tariff: Money,
    /// Cargo destroyed in transit.
    pub lost: f32,
    /// Risk roll applied to this trip.
    pub risk: f32,
    /// Realised margin for the importing side, in cents.
    pub margin: Money,
}

/// Outcome of liquidating an insolvent firm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BankruptcyReport {
    pub firm_id: u32,
    pub tribe_id: u32,
    pub debt_written_off: Money,
    pub cash_to_creditors: Money,
    pub inventory_liquidated: f32,
    pub inventory_lost: f32,
    pub workers: u16,
}

// ---------------------------------------------------------------------------
// Per-tribe economy state and inputs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TribeEconomyInput {
    pub tribe_id: u32,
    pub population: u32,
    pub tax_rate: f32,
    pub era: u8,
    pub farms: u16,
    pub workshops: u16,
    pub labs: u16,
    pub markets: u16,
    pub food_stock: f32,
    /// Food physically delivered by fields and livestock this tick (already
    /// net of spoilage and feed). Replaces the old farm counter in pricing.
    pub agri_food_supply: f32,
    pub wood_stock: f32,
    pub ore_stock: f32,
    pub goods_stock: f32,
    pub materials: f32,
    pub at_war: bool,
    /// Physical infrastructure quality observed by the economy this tick.
    /// Defaults are neutral so isolated unit tests remain valid.
    pub road_quality: f32,
    pub water_coverage: f32,
    pub power_coverage: f32,
    pub telecom_coverage: f32,
    /// Market throughput multiplier (roads, rail, ports, telecom).
    pub trade_multiplier: f32,
    /// Cost/time multiplier applied to trade routes (lower is better).
    pub transport_cost: f32,
    /// Village centre on the world grid, used for real route distance/risk.
    pub center_x: f32,
    pub center_y: f32,
}

impl Default for TribeEconomyInput {
    fn default() -> Self {
        Self {
            tribe_id: 0,
            population: 0,
            tax_rate: 0.0,
            era: 0,
            farms: 0,
            workshops: 0,
            labs: 0,
            markets: 0,
            food_stock: 0.0,
            agri_food_supply: 0.0,
            wood_stock: 0.0,
            ore_stock: 0.0,
            goods_stock: 0.0,
            materials: 0.0,
            at_war: false,
            road_quality: 0.0,
            water_coverage: 0.0,
            power_coverage: 0.0,
            telecom_coverage: 0.0,
            trade_multiplier: 1.0,
            transport_cost: 1.0,
            center_x: 0.0,
            center_y: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TribeEconomy {
    pub tribe_id: u32,
    pub market: Market,
    pub population: u32,
    pub tax_rate: f32,
    pub food_security: f32,
    pub last_tax: Money,
    pub route_cooldown: f32,
    /// Infrastructure transport cost multiplier applied to planned routes.
    pub transport_mult: f32,
    /// Tribal credit market (bank reserves, lending rate, default record).
    pub credit: CreditMarket,
    /// Public capital accumulated by treasury-funded works (wells, roads,
    /// granaries, schools). Raises productivity and trade throughput modestly.
    pub public_capital: f32,
    pub public_spending: Money,
    pub tax_income: Money,
    pub tax_profit: Money,
    pub tax_sales: Money,
    pub tax_tariff: Money,
    pub wages_paid: Money,
    /// Basket price index (1.0 = long-run reference prices).
    pub cpi: f32,
    pub cpi_prev: f32,
    /// Smoothed annualised basket inflation.
    pub inflation: f32,
    /// Average daily wage per worker in wealth units.
    pub wage_level: f32,
    /// Last known centre on the world grid for trade distance.
    pub center_x: f32,
    pub center_y: f32,
    /// Physical cargo lost on routes ending at this tribe.
    pub cargo_lost: f32,
    pub(crate) last_price_move: Option<(ItemId, f32, f32)>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EconomyStats {
    pub goods_crafted: f32,
    pub food_grown: f32,
    pub taxes_collected: Money,
    pub route_trades: u64,
    pub market_volume: f32,
    // -- firm sector depth ---------------------------------------------------
    pub wages_paid: Money,
    pub profits: Money,
    /// Operating losses booked by firms, in cents.
    pub losses: Money,
    pub interest_paid: Money,
    pub credit_issued: Money,
    pub loan_defaults: u64,
    pub chain_output: f32,
    pub public_investment: Money,
    pub income_tax: Money,
    pub profit_tax: Money,
    // -- price, bottleneck and trade depth ----------------------------------
    /// Settlements in which missing inputs capped production.
    pub input_shortages: u64,
    /// Firms liquidated after sustained losses.
    pub bankruptcies: u64,
    /// Import duties retained by destination treasuries.
    pub tariffs: Money,
    /// Physical cargo destroyed by route risk.
    pub cargo_lost: f32,
    /// Realised margin on completed trade routes (revenue - cost).
    pub route_margin: Money,
}

#[derive(Clone, Debug)]
pub struct CraftOutcome {
    pub wood_used: f32,
    pub ore_used: f32,
    pub goods: f32,
    pub batches: f32,
}

// ---------------------------------------------------------------------------
// Economy
// ---------------------------------------------------------------------------

/// Hard cap on firms. Keeps per-tick work and memory bounded regardless of
/// how many recipes the data pack grows to.
pub const MAX_FIRMS: usize = 512;
/// One-off capitalisation of an auto-founded processing firm, in cents.
const AUTO_FIRM_CAPITAL: Money = 900;
/// Maximum number of auto-founded processor firms per tribe.
const MAX_CHAIN_FIRMS_PER_TRIBE: usize = 8;
/// Baseline loan term in days.
const LOAN_TERM_DAYS: f32 = 180.0;

pub struct Economy {
    pub registry: ItemRegistry,
    pub recipes: Vec<Recipe>,
    pub ledger: Ledger,
    pub tribes: BTreeMap<u32, TribeEconomy>,
    pub firms: Vec<Firm>,
    pub routes: Vec<TradeRoute>,
    pub log: VecDeque<String>,
    pub stats: EconomyStats,
    pub tax_policy: TaxPolicy,
    pub blockades: Vec<(u32, u32)>,
    pub(crate) next_firm_id: u32,
    pub(crate) next_route_id: u32,
    rng: StdRng,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaxPolicy {
    pub income_rate: f32,
    pub sales_rate: f32,
    pub tariff_rate: f32,
    /// Tax on positive firm operating profit.
    pub profit_rate: f32,
    /// Withheld from gross wages at settlement.
    pub payroll_rate: f32,
    /// Share of after-tax profit distributed to owners (rest is retained).
    pub dividend_share: f32,
    /// Share of treasury revenue reserved for public works.
    pub public_works_rate: f32,
}

impl Default for TaxPolicy {
    fn default() -> Self {
        Self {
            income_rate: 0.10,
            sales_rate: 0.04,
            tariff_rate: 0.06,
            profit_rate: 0.15,
            payroll_rate: 0.08,
            dividend_share: 0.50,
            public_works_rate: 0.25,
        }
    }
}

impl Economy {
    pub fn new(seed: u64) -> Self {
        Self {
            registry: ItemRegistry::new(),
            recipes: default_recipes(),
            ledger: Ledger::default(),
            tribes: BTreeMap::new(),
            firms: Vec::new(),
            routes: Vec::new(),
            log: VecDeque::with_capacity(40),
            stats: EconomyStats::default(),
            tax_policy: TaxPolicy::default(),
            blockades: Vec::new(),
            next_firm_id: 1,
            next_route_id: 1,
            rng: StdRng::seed_from_u64(seed ^ 0xE0C0_2026),
        }
    }

    pub fn push_log(&mut self, year: f64, message: String) {
        if self.log.len() >= 36 {
            self.log.pop_front();
        }
        self.log.push_back(format!("[Yr {:.1}] {}", year, message));
    }

    pub fn recipe(&self, id: RecipeId) -> Option<&Recipe> {
        self.recipes.iter().find(|r| r.id == id)
    }

    pub fn ensure_tribe(&mut self, tribe_id: u32, tax_rate: f32) -> &mut TribeEconomy {
        let registry = &self.registry;
        let sales_rate = self.tax_policy.sales_rate;
        self.tribes.entry(tribe_id).or_insert_with(|| TribeEconomy {
            tribe_id,
            market: Market::new(tribe_id, registry, sales_rate),
            population: 0,
            tax_rate: tax_rate.clamp(0.0, 1.0),
            food_security: 1.0,
            last_tax: 0,
            route_cooldown: 20.0,
            transport_mult: 1.0,
            credit: CreditMarket::new(tribe_id),
            public_capital: 0.0,
            public_spending: 0,
            tax_income: 0,
            tax_profit: 0,
            tax_sales: 0,
            tax_tariff: 0,
            wages_paid: 0,
            cpi: 1.0,
            cpi_prev: 1.0,
            inflation: 0.0,
            wage_level: 0.0,
            center_x: 0.0,
            center_y: 0.0,
            cargo_lost: 0.0,
            last_price_move: None,
        })
    }

    pub fn treasury(&self, tribe_id: u32) -> Money {
        self.ledger.balance(AccountId::Treasury(tribe_id))
    }

    /// Mint tax receipts into a tribe treasury. Integration uses this when the
    /// household sector (being wealth) pays tax.
    pub fn credit_treasury(&mut self, tribe_id: u32, amount: Money) {
        let amount = self
            .ledger
            .mint_from(AccountId::Treasury(tribe_id), amount, MintSource::Tax);
        self.stats.taxes_collected += amount;
        if let Some(t) = self.tribes.get_mut(&tribe_id) {
            t.last_tax = amount;
        }
    }

    /// Spend public money. The caller is responsible for crediting the same
    /// value to households if the spend is a transfer.
    pub fn spend_treasury(&mut self, tribe_id: u32, amount: Money) -> Money {
        self.ledger.burn(AccountId::Treasury(tribe_id), amount)
    }

    pub fn mint_households(&mut self, tribe_id: u32, amount: Money) -> Money {
        self.ledger
            .mint_from(AccountId::Household(tribe_id), amount, MintSource::Household)
    }

    pub fn collect_income_tax(&mut self, tribe_id: u32, rate: f32) -> Money {
        let from = AccountId::Household(tribe_id);
        let balance = self.ledger.balance(from);
        let due = (balance as f64 * rate.clamp(0.0, 1.0) as f64).round() as Money;
        let paid = self
            .ledger
            .transfer(from, AccountId::Treasury(tribe_id), due);
        self.stats.taxes_collected += paid;
        paid
    }

    pub fn price(&self, tribe_id: u32, item: ItemId) -> f32 {
        self.tribes
            .get(&tribe_id)
            .map(|t| t.market.price(item))
            .unwrap_or_else(|| self.registry.base_price(item))
    }

    pub fn market_volume(&self, tribe_id: u32) -> f32 {
        self.tribes
            .get(&tribe_id)
            .map(|t| t.market.books.values().map(|b| b.volume).sum::<f32>())
            .unwrap_or(0.0)
    }

    /// Average daily wage per worker in wealth units, from the firms that
    /// actually operate in this tribe.
    pub fn average_wage_units(&self, tribe_id: u32) -> f32 {
        let mut wages = 0.0f64;
        let mut workers = 0u64;
        for f in self.firms.iter().filter(|f| f.tribe_id == tribe_id) {
            wages += f.wage as f64 * f.workers as f64;
            workers += f.workers as u64;
        }
        if workers == 0 {
            0.0
        } else {
            (wages / workers as f64 / 100.0) as f32
        }
    }

    /// Cash cost of one unit for every item that a known recipe can produce:
    /// labour at the local wage plus inputs at local market prices.
    pub fn unit_costs(&self, tribe_id: u32) -> BTreeMap<ItemId, f32> {
        let wage = self.average_wage_units(tribe_id);
        let mut out: BTreeMap<ItemId, f32> = BTreeMap::new();
        for recipe in &self.recipes {
            let output = recipe.output_qty.max(0.01);
            let labor = recipe.labor_days.max(0.0) * wage;
            let inputs: f32 = recipe
                .inputs
                .iter()
                .map(|(item, qty)| self.price(tribe_id, *item) * *qty)
                .sum();
            let unit = (labor + inputs) / output;
            if !unit.is_finite() || unit <= 0.0 {
                continue;
            }
            let entry = out.entry(recipe.output).or_insert(unit);
            if unit < *entry {
                *entry = unit;
            }
        }
        out
    }

    /// Value-weighted basket price index against long-run reference prices.
    pub fn basket_index(&self, tribe_id: u32) -> f32 {
        let Some(t) = self.tribes.get(&tribe_id) else {
            return 1.0;
        };
        let mut value = 0.0f64;
        let mut reference = 0.0f64;
        for (item, book) in &t.market.books {
            let base = self.registry.base_price(*item).max(0.01) as f64;
            value += book.price as f64 * base;
            reference += base * base;
        }
        if reference <= 0.0 {
            1.0
        } else {
            (value / reference) as f32
        }
    }

    pub fn inflation(&self, tribe_id: u32) -> f32 {
        self.tribes
            .get(&tribe_id)
            .map(|t| t.inflation)
            .unwrap_or(0.0)
    }

    /// Items whose current market is materially short of supply. Returns
    /// (item, price, shortage, stock) sorted by shortage, worst first.
    pub fn shortage_report(&self, tribe_id: u32) -> Vec<(ItemId, f32, f32, f32)> {
        let Some(t) = self.tribes.get(&tribe_id) else {
            return Vec::new();
        };
        let mut rows: Vec<(ItemId, f32, f32, f32)> = t
            .market
            .books
            .values()
            .filter(|b| b.shortage > 0.10)
            .map(|b| {
                (
                    b.item,
                    b.price,
                    b.shortage,
                    t.market.stock.amount(b.item),
                )
            })
            .collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        rows
    }

    /// Great-circle-free distance proxy on the wrapped world grid. The economy
    /// stores village centres, so route risk is a real function of geography.
    fn route_distance(&self, a: u32, b: u32) -> f32 {
        const WORLD_W: f32 = 1280.0;
        let (Some(ta), Some(tb)) = (self.tribes.get(&a), self.tribes.get(&b)) else {
            return 0.0;
        };
        let mut dx = (ta.center_x - tb.center_x).abs();
        if dx > WORLD_W * 0.5 {
            dx = WORLD_W - dx;
        }
        let dy = ta.center_y - tb.center_y;
        (dx * dx + dy * dy).sqrt()
    }

    /// Transit risk from distance and weak transport. Blockaded pairs never
    /// plan a route at all, so war risk is handled before this point.
    fn route_risk(&self, from: u32, to: u32) -> f32 {
        let distance = self.route_distance(from, to).max(0.0);
        let transport = self
            .tribes
            .get(&from)
            .map(|t| t.transport_mult.clamp(0.5, 2.0))
            .unwrap_or(1.0);
        ((distance / 1280.0) * 0.45 + (transport - 1.0).max(0.0) * 0.12).clamp(0.0, 0.55)
    }

    /// Record physical agricultural deliveries in the local market. Unlike the
    /// old abstract `farm_output`, the quantities come from real fields,
    /// herds and barn stocks owned by the agriculture module.
    pub fn record_agricultural_supply(
        &mut self,
        tribe_id: u32,
        food: f32,
        fibre: f32,
        wool: f32,
        hides: f32,
    ) {
        let mut food_recorded = 0.0;
        let mut goods_recorded = 0.0;
        {
            let t = self.ensure_tribe(tribe_id, 0.0);
            if food > 0.0 {
                t.market.record_supply(ITEM_FOOD, food);
                t.market.stock.add(ITEM_FOOD, food * 0.04);
                food_recorded = food;
            }
            let goods = fibre + wool * 0.5 + hides * 1.5;
            if goods > 0.0 {
                t.market.record_supply(ITEM_GOODS, goods * 0.35);
                t.market.stock.add(ITEM_GOODS, goods * 0.02);
                goods_recorded = goods * 0.35;
            }
        }
        self.stats.food_grown += food_recorded;
        self.stats.goods_crafted += goods_recorded;
    }

    /// Record physical goods delivered by an inter-village caravan so the
    /// destination market sees real supply and the origin sees the lost stock
    /// as demand. No money is created; the caravan already moved atoms.
    pub fn record_caravan_flow(
        &mut self,
        from_tribe: u32,
        to_tribe: u32,
        item: ItemId,
        qty: f32,
    ) {
        if !qty.is_finite() || qty <= 0.0 {
            return;
        }
        self.ensure_tribe(to_tribe, 0.0)
            .market
            .record_supply(item, qty);
        self.ensure_tribe(from_tribe, 0.0)
            .market
            .record_demand(item, qty);
    }

    /// How far a tribe's local market price has moved above the long-run
    /// reference price. 0 = at/below base, 1 = at least twice base, and the
    /// value is capped so a single hyper-inflated good cannot dominate a war
    /// decision. This is the direct bridge between prices and conflict
    /// pressure.
    pub fn scarcity_index(&self, tribe_id: u32, item: ItemId) -> f32 {
        let base = self.registry.base_price(item).max(0.01);
        let price = self.price(tribe_id, item).max(0.01);
        ((price / base - 1.0) / 1.5).clamp(0.0, 1.0)
    }

    /// Combined food/ore/goods market stress for a tribe. Used by conflict and
    /// institutions as a price-driven scarcity signal independent of the
    /// physical stock fields.
    pub fn strategic_scarcity(&self, tribe_id: u32) -> f32 {
        (self.scarcity_index(tribe_id, ITEM_FOOD) * 0.52
            + self.scarcity_index(tribe_id, ITEM_ORE) * 0.33
            + self.scarcity_index(tribe_id, ITEM_GOODS) * 0.15)
            .clamp(0.0, 1.0)
    }

    /// Total cargo value currently moving on a tribe's routes. Conflict uses
    /// this as the prize value of cutting the enemy's trade.
    pub fn route_value(&self, tribe_id: u32) -> f32 {
        self.routes
            .iter()
            .filter(|r| r.active && (r.from_tribe == tribe_id || r.to_tribe == tribe_id))
            .map(|r| r.quantity * r.unit_price)
            .sum()
    }

    pub fn is_blockaded(&self, a: u32, b: u32) -> bool {
        self.blockades
            .iter()
            .any(|&(x, y)| (x == a && y == b) || (x == b && y == a))
    }

    /// Replace the set of blockaded pairs. Called by the conflict layer from
    /// the authoritative list of active wars.
    pub fn set_blockades(&mut self, pairs: Vec<(u32, u32)>) {
        self.blockades = pairs;
    }

    /// Recipe-driven farm output. Used by civilization for each finished farm.
    pub fn farm_output(&mut self, farms: u16, era_mult: f32, dt_days: f32) -> f32 {
        let Some(recipe) = self.recipe(RecipeId::GrowFood) else {
            return 0.0;
        };
        let labor = farms as f32 * era_mult.max(0.2) * dt_days.max(0.0);
        let batches = labor / recipe.labor_days.max(0.01);
        let output = batches * recipe.output_qty;
        self.stats.food_grown += output;
        output
    }

    /// Recipe-driven workshop conversion of Wood + Ore into finished Goods.
    ///
    /// `wood` and `ore` are the tribe's physical stock fields. The returned
    /// outcome tells the caller exactly how much was consumed, replacing the
    /// old hard-coded 0.55 / 0.45 fractions.
    pub fn craft_goods(
        &mut self,
        tribe_id: u32,
        wood: &mut f32,
        ore: &mut f32,
        workshops: u16,
        labs: u16,
        era_mult: f32,
        dt_days: f32,
    ) -> CraftOutcome {
        let Some(recipe) = self.recipe(RecipeId::CraftGoods) else {
            return CraftOutcome {
                wood_used: 0.0,
                ore_used: 0.0,
                goods: 0.0,
                batches: 0.0,
            };
        };
        let capacity =
            (workshops as f32 * 1.45 + labs as f32 * 2.5) * era_mult.max(0.2) * dt_days.max(0.0)
                / recipe.labor_days.max(0.01)
                * 0.45;
        let wood_per = recipe
            .inputs
            .iter()
            .find(|(i, _)| *i == ITEM_WOOD)
            .map(|(_, q)| *q)
            .unwrap_or(0.0);
        let ore_per = recipe
            .inputs
            .iter()
            .find(|(i, _)| *i == ITEM_ORE)
            .map(|(_, q)| *q)
            .unwrap_or(0.0);
        let mut batches = capacity;
        if wood_per > 0.0 {
            batches = batches.min(*wood / wood_per);
        }
        if ore_per > 0.0 {
            batches = batches.min(*ore / ore_per);
        }
        batches = batches.max(0.0);
        let wood_used = batches * wood_per;
        let ore_used = batches * ore_per;
        *wood = (*wood - wood_used).max(0.0);
        *ore = (*ore - ore_used).max(0.0);
        let goods = batches * recipe.output_qty;

        if let Some(t) = self.tribes.get_mut(&tribe_id) {
            t.market.record_supply(ITEM_GOODS, goods);
            t.market.record_demand(ITEM_WOOD, wood_used);
            t.market.record_demand(ITEM_ORE, ore_used);
        }
        self.stats.goods_crafted += goods;
        CraftOutcome {
            wood_used,
            ore_used,
            goods,
            batches,
        }
    }

    // -- market settlement --------------------------------------------------

    pub fn sell_to_market(
        &mut self,
        tribe_id: u32,
        seller: AccountId,
        inventory: &mut Inventory,
        item: ItemId,
        qty: f32,
    ) -> f32 {
        self.sell_to_market_ex(tribe_id, seller, inventory, item, qty).0
    }

    /// Sell to the market and return both the units sold and the exact cents
    /// received, so firm profit is a cash figure rather than a re-estimate.
    pub fn sell_to_market_ex(
        &mut self,
        tribe_id: u32,
        seller: AccountId,
        inventory: &mut Inventory,
        item: ItemId,
        qty: f32,
    ) -> (f32, Money) {
        let price = self.price(tribe_id, item) * 0.96;
        if price <= 0.0 {
            return (0.0, 0);
        }
        let treasury = AccountId::Treasury(tribe_id);
        let affordable = (self.ledger.balance(treasury) as f32 / price).max(0.0);
        let offered = inventory.take(item, qty.max(0.0));
        let sold = offered.min(affordable);
        if sold < offered {
            inventory.add(item, offered - sold);
        }
        if sold <= 0.0 {
            return (0.0, 0);
        }
        let total = money_from_units(sold * price);
        let paid = self.ledger.transfer(treasury, seller, total);
        if paid < total {
            // Should not happen because `sold` was capped by treasury, but
            // guard against rounding: return the unpayable units to seller.
            let unpaid_units = (total - paid) as f32 / 100.0 / price;
            let back = sold.min(unpaid_units);
            inventory.add(item, back);
            let sold = sold - back;
            self.ensure_tribe(tribe_id, 0.0)
                .market
                .stock
                .add(item, sold);
            self.ensure_tribe(tribe_id, 0.0)
                .market
                .record_supply(item, sold);
            return (sold, paid);
        }
        let market = &mut self.ensure_tribe(tribe_id, 0.0).market;
        market.stock.add(item, sold);
        market.record_supply(item, sold);
        if let Some(book) = market.book_mut(item) {
            book.volume += sold;
            book.trades += 1;
        }
        self.stats.market_volume += sold;
        (sold, paid)
    }

    pub fn buy_from_market(
        &mut self,
        tribe_id: u32,
        buyer: AccountId,
        inventory: &mut Inventory,
        item: ItemId,
        qty: f32,
    ) -> f32 {
        self.buy_from_market_ex(tribe_id, buyer, inventory, item, qty).0
    }

    /// Buy from the market and return the units received and the exact cents
    /// paid.
    pub fn buy_from_market_ex(
        &mut self,
        tribe_id: u32,
        buyer: AccountId,
        inventory: &mut Inventory,
        item: ItemId,
        qty: f32,
    ) -> (f32, Money) {
        let price = self.price(tribe_id, item) * 1.04;
        if price <= 0.0 {
            return (0.0, 0);
        }
        let stock = self
            .tribes
            .get(&tribe_id)
            .map(|t| t.market.stock.amount(item))
            .unwrap_or(0.0);
        let affordable = (self.ledger.balance(buyer) as f32 / price).max(0.0);
        let fill = stock.min(qty.max(0.0)).min(affordable);
        if fill <= 0.0 {
            return (0.0, 0);
        }
        let total = money_from_units(fill * price);
        let paid = self
            .ledger
            .transfer(buyer, AccountId::Treasury(tribe_id), total);
        if paid <= 0 {
            return (0.0, 0);
        }
        let units = (paid as f32 / 100.0 / price).min(fill);
        let taken = self
            .ensure_tribe(tribe_id, 0.0)
            .market
            .stock
            .take(item, units);
        inventory.add(item, taken);
        let market = &mut self.ensure_tribe(tribe_id, 0.0).market;
        market.record_demand(item, taken);
        if let Some(book) = market.book_mut(item) {
            book.volume += taken;
            book.trades += 1;
        }
        self.stats.market_volume += taken;
        (taken, paid)
    }

    // -- firms --------------------------------------------------------------

    pub fn found_firm(
        &mut self,
        tribe_id: u32,
        kind: FirmKind,
        workers: u16,
        wage: Money,
        capital: Money,
    ) -> u32 {
        self.found_firm_with_recipe(tribe_id, kind, kind.recipe(), workers, wage, capital)
    }

    /// Found a firm that runs an arbitrary data-pack recipe. This is the entry
    /// point used for production chains: `kind` is only the physical category,
    /// while `recipe` decides inputs and output.
    pub fn found_firm_with_recipe(
        &mut self,
        tribe_id: u32,
        kind: FirmKind,
        recipe: RecipeId,
        workers: u16,
        wage: Money,
        capital: Money,
    ) -> u32 {
        let id = self.next_firm_id;
        self.next_firm_id += 1;
        let capital = capital.max(0);
        self.ledger.mint_from(
            AccountId::Firm(id),
            capital,
            MintSource::Endowment,
        );
        let mut firm = Firm::with_recipe(id, tribe_id, kind, recipe, workers, wage);
        firm.capital = capital;
        firm.equity = capital;
        self.firms.push(firm);
        id
    }

    pub fn firm_cash(&self, firm_id: u32) -> Money {
        self.ledger.balance(AccountId::Firm(firm_id))
    }

    pub fn pay_wage(&mut self, firm_id: u32, worker: AccountId, amount: Money) -> Money {
        self.ledger
            .transfer(AccountId::Firm(firm_id), worker, amount)
    }

    fn firm_index(&self, firm_id: u32) -> Option<usize> {
        self.firms.iter().position(|f| f.id == firm_id)
    }

    /// Estimated probability that a firm fails to service its debt. Cash
    /// coverage, leverage and missed payments all contribute; nothing is
    /// authored.
    pub fn firm_default_risk(&self, firm_id: u32) -> f32 {
        let Some(idx) = self.firm_index(firm_id) else {
            return 1.0;
        };
        let f = &self.firms[idx];
        if f.debt <= 0 {
            return 0.0;
        }
        let cash = self.ledger.balance(AccountId::Firm(firm_id)).max(0) as f32;
        let debt = f.debt as f32;
        let coverage = (cash / debt.max(1.0)).clamp(0.0, 1.0);
        let arrears = (f.arrears as f32 / debt.max(1.0)).clamp(0.0, 1.0);
        let profitability = if f.profit_last < 0 { 0.20 } else { 0.0 };
        (0.02 + f.leverage().min(5.0) * 0.10 + (1.0 - coverage) * 0.35
            + arrears * 0.35
            + profitability)
            .clamp(0.005, 0.98)
    }

    /// Borrow from the tribe's credit market. The bank creates a deposit and
    /// the firm owes principal plus interest; the amount is capped by a
    /// collateral/working-capital limit so no firm can borrow without bound.
    pub fn borrow(&mut self, firm_id: u32, requested: Money) -> Option<LoanTerms> {
        let idx = self.firm_index(firm_id)?;
        let tribe_id = self.firms[idx].tribe_id;
        let debt = self.firms[idx].debt.max(0);
        let risk = self.firm_default_risk(firm_id);
        let rate = self
            .ensure_tribe(tribe_id, 0.0)
            .credit
            .quote_rate(risk);
        // Collateral plus a small working-capital line, so a young firm with
        // no capital can still buy its first inputs.
        let limit = self.firms[idx]
            .capital
            .saturating_mul(2)
            .saturating_add(600)
            .saturating_add(money_from_units(40.0));
        let capacity = (limit - debt).max(0);
        let amount = requested.max(0).min(capacity);
        if amount <= 0 {
            return None;
        }
        self.ledger.mint_from(
            AccountId::Bank(tribe_id),
            amount,
            MintSource::Credit,
        );
        let paid = self
            .ledger
            .transfer(AccountId::Bank(tribe_id), AccountId::Firm(firm_id), amount);
        if paid <= 0 {
            return None;
        }
        let f = &mut self.firms[idx];
        f.debt = f.debt.saturating_add(paid);
        f.loan_rate = rate;
        f.loan_days_left = LOAN_TERM_DAYS;
        f.last_default = false;
        {
            let credit = &mut self.ensure_tribe(tribe_id, 0.0).credit;
            credit.credit_issued = credit.credit_issued.saturating_add(paid);
            credit.lending_rate = (credit.lending_rate * 0.8 + rate * 0.2).clamp(0.01, 0.75);
        }
        self.stats.credit_issued = self.stats.credit_issued.saturating_add(paid);
        Some(LoanTerms {
            amount: paid,
            rate,
            term_days: LOAN_TERM_DAYS,
            risk,
        })
    }

    /// Make sure a firm can cover an imminent payment by borrowing the
    /// shortfall. Returns the cash available afterwards.
    fn ensure_firm_liquidity(&mut self, firm_id: u32, needed: Money) -> Money {
        let cash = self.firm_cash(firm_id).max(0);
        if cash >= needed {
            return cash;
        }
        let short = needed - cash;
        self.borrow(firm_id, short);
        self.firm_cash(firm_id).max(0)
    }

    /// Charge interest for `dt_days` and, when the term ends, attempt to repay
    /// principal. A firm with no cash and mounting arrears is written off: the
    /// debt is cleared, the default is recorded and the tribal risk premium
    /// rises.
    pub fn service_debt(&mut self, firm_id: u32, dt_days: f32) -> DebtService {
        let Some(idx) = self.firm_index(firm_id) else {
            return DebtService::default();
        };
        let dt = dt_days.clamp(0.0, 730.0);
        let debt = self.firms[idx].debt.max(0);
        if debt <= 0 || dt <= 0.0 {
            return DebtService::default();
        }
        let rate = self.firms[idx].loan_rate.max(0.0);
        let interest_due = (debt as f64 * rate as f64 * dt as f64 / 365.0).round() as Money;
        let tribe_id = self.firms[idx].tribe_id;
        let bank = AccountId::Bank(tribe_id);
        let firm_acc = AccountId::Firm(firm_id);
        let interest_paid = self.ledger.transfer(firm_acc, bank, interest_due);
        {
            let f = &mut self.firms[idx];
            f.arrears = f
                .arrears
                .saturating_add((interest_due - interest_paid).max(0));
            f.loan_days_left -= dt;
        }
        self.stats.interest_paid = self.stats.interest_paid.saturating_add(interest_paid);
        if interest_paid > 0 {
            let credit = &mut self.ensure_tribe(tribe_id, 0.0).credit;
            credit.interest_earned = credit.interest_earned.saturating_add(interest_paid);
        }

        let mut principal_paid = 0;
        let days_left = self.firms[idx].loan_days_left;
        if days_left <= 0.0 {
            let cash = self.firm_cash(firm_id).max(0);
            let due = self.firms[idx].debt.min(cash);
            principal_paid = self.ledger.transfer(firm_acc, bank, due);
            let f = &mut self.firms[idx];
            f.debt = f.debt.saturating_sub(principal_paid);
            if principal_paid > 0 {
                f.loan_days_left = LOAN_TERM_DAYS;
            }
        }

        let f = &self.firms[idx];
        let cash = self.firm_cash(firm_id).max(0);
        let debt_now = f.debt.max(0);
        let overdue = f.arrears >= (debt_now / 4).max(COIN) || days_left <= 0.0;
        let distressed = cash * 2 < debt_now && overdue;
        let mut result = DebtService {
            interest_due,
            interest_paid,
            principal_paid,
            defaulted: false,
            written_off: 0,
        };
        if distressed && debt_now > 0 {
            let written = debt_now;
            {
                let f = &mut self.firms[idx];
                f.debt = 0;
                f.arrears = 0;
                f.loan_days_left = 0.0;
                f.last_default = true;
                // Collateral is impaired when the loan is written off.
                f.capital = (f.capital / 2).max(0);
            }
            let credit = &mut self.ensure_tribe(tribe_id, 0.0).credit;
            credit.observe_default(written);
            credit.lending_rate = (credit.lending_rate + 0.05).clamp(0.01, 0.75);
            self.stats.loan_defaults = self.stats.loan_defaults.saturating_add(1);
            result.defaulted = true;
            result.written_off = written;
        }
        let cash_after = self.firm_cash(firm_id);
        let f = &mut self.firms[idx];
        f.equity = f.capital + cash_after - f.debt;
        result
    }

    /// Tax a firm's last operating profit. Transfers from firm cash to the
    /// tribal treasury; unpaid tax is simply not collected.
    pub fn tax_firm_profit(&mut self, firm_id: u32, rate: f32) -> Money {
        let Some(idx) = self.firm_index(firm_id) else {
            return 0;
        };
        let tribe_id = self.firms[idx].tribe_id;
        let profit = self.firms[idx].profit_last.max(0);
        let due = (profit as f64 * rate.clamp(0.0, 0.9) as f64).round() as Money;
        let paid = self.ledger.transfer(
            AccountId::Firm(firm_id),
            AccountId::Treasury(tribe_id),
            due,
        );
        if paid > 0 {
            self.stats.taxes_collected = self.stats.taxes_collected.saturating_add(paid);
            self.stats.profit_tax = self.stats.profit_tax.saturating_add(paid);
            let t = self.ensure_tribe(tribe_id, 0.0);
            t.tax_profit = t.tax_profit.saturating_add(paid);
            t.last_tax = t.last_tax.saturating_add(paid);
        }
        paid
    }

    /// Distribute a share of distributable profit to the firm's owner.
    pub fn pay_dividend(&mut self, firm_id: u32, share: f32) -> Money {
        let Some(idx) = self.firm_index(firm_id) else {
            return 0;
        };
        let owner = self.firms[idx].owner.account();
        let profit = self.firms[idx].profit_last.max(0);
        let due = (profit as f64 * share.clamp(0.0, 1.0) as f64).round() as Money;
        self.ledger.transfer(AccountId::Firm(firm_id), owner, due)
    }

    /// Snapshots for the inspector. These read only, never mutate.
    pub fn credit_report(&self, tribe_id: u32) -> CreditReport {
        self.tribes
            .get(&tribe_id)
            .map(|t| CreditReport {
                base_rate: t.credit.base_rate,
                lending_rate: t.credit.lending_rate,
                credit_issued: t.credit.credit_issued,
                interest_earned: t.credit.interest_earned,
                written_off: t.credit.written_off,
                defaults: t.credit.defaults,
            })
            .unwrap_or_default()
    }

    pub fn firm_sector_stats(&self, tribe_id: u32) -> FirmSectorStats {
        let mut out = FirmSectorStats::default();
        for f in self.firms.iter().filter(|f| f.tribe_id == tribe_id) {
            out.firms += 1;
            out.workers += f.workers as u32;
            out.capital = out.capital.saturating_add(f.capital);
            out.debt = out.debt.saturating_add(f.debt);
            out.output += f.output_sold;
        }
        out.cash = (0..self.firms.len())
            .filter(|i| self.firms[*i].tribe_id == tribe_id)
            .map(|i| self.firm_cash(self.firms[i].id))
            .sum();
        out.equity = out.capital + out.cash - out.debt;
        out.profit_last = self
            .firms
            .iter()
            .filter(|f| f.tribe_id == tribe_id)
            .map(|f| f.profit_last)
            .sum();
        if let Some(t) = self.tribes.get(&tribe_id) {
            out.lending_rate = t.credit.lending_rate;
            out.defaults = t.credit.defaults;
            out.wages_last = t.wages_paid;
        }
        out
    }

    // -- recipe-driven production chains ------------------------------------

    /// Recipes that transform inputs into outputs, in dependency order. The
    /// order is derived from the data pack each time, so appending a recipe to
    /// `recipes.json` automatically extends the chain.
    pub fn production_order(&self) -> Vec<RecipeId> {
        let mut chain: Vec<&Recipe> = self
            .recipes
            .iter()
            .filter(|r| !r.inputs.is_empty())
            .collect();
        chain.sort_by_key(|r| (self.recipe_depth(r.id), r.id.0));
        chain.into_iter().map(|r| r.id).collect()
    }

    /// Longest input chain leading to this recipe's output. Used only to sort
    /// production, with a hard cap so a malformed (cyclic) data pack cannot
    /// loop.
    pub fn recipe_depth(&self, id: RecipeId) -> u32 {
        let mut depth = 0;
        let mut frontier = vec![id];
        let mut guard = 0;
        while !frontier.is_empty() && guard < 32 {
            guard += 1;
            let mut next = Vec::new();
            let mut grew = false;
            for rid in frontier {
                let Some(recipe) = self.recipe(rid) else {
                    continue;
                };
                for (item, _) in &recipe.inputs {
                    if let Some(upstream) = self.recipes.iter().find(|r| r.output == *item) {
                        if upstream.id != rid {
                            next.push(upstream.id);
                            grew = true;
                        }
                    }
                }
            }
            if grew {
                depth += 1;
            }
            frontier = next;
        }
        depth
    }

    /// Ensure that every transformable data recipe has at most one firm in this
    /// tribe, subject to era, demand and hard caps. Firms are only created
    /// when the output is scarce or priced near its reference value.
    pub fn ensure_chain_firms(&mut self, input: &TribeEconomyInput) -> usize {
        if input.population == 0 || (input.markets == 0 && input.workshops == 0 && input.era == 0) {
            return 0;
        }
        if self.firms.len() >= MAX_FIRMS {
            return 0;
        }
        let mut founded = 0;
        let order = self.production_order();
        for rid in order {
            if self.firms.len() >= MAX_FIRMS {
                break;
            }
            let tribe_firms = self
                .firms
                .iter()
                .filter(|f| f.tribe_id == input.tribe_id && f.recipe == rid)
                .count();
            if tribe_firms > 0 {
                continue;
            }
            let total: usize = self
                .firms
                .iter()
                .filter(|f| f.tribe_id == input.tribe_id)
                .count();
            if total >= MAX_CHAIN_FIRMS_PER_TRIBE {
                break;
            }
            let Some(recipe) = self.recipe(rid).cloned() else {
                continue;
            };
            let class = self.registry.get(recipe.output).class;
            if class == ItemClass::Capital && input.era == 0 {
                continue;
            }
            let stock = self
                .tribes
                .get(&input.tribe_id)
                .map(|t| t.market.stock.amount(recipe.output))
                .unwrap_or(0.0);
            let price = self.price(input.tribe_id, recipe.output);
            let base = self.registry.base_price(recipe.output).max(0.05);
            if stock > 12.0 && price < base * 0.85 {
                continue;
            }
            // Do not create a firm that cannot buy even one batch of inputs
            // from the local market; wait until the upstream stage exists.
            let inputs_ready = recipe.inputs.iter().all(|(item, per)| {
                self.tribes
                    .get(&input.tribe_id)
                    .map(|t| t.market.stock.amount(*item) >= per * 0.5)
                    .unwrap_or(false)
            });
            if !inputs_ready {
                continue;
            }
            let workers = (input.population / 40).clamp(1, 6) as u16;
            let wage = money_from_units(1.1);
            let kind = FirmKind::for_output_class(class);
            let id = self.found_firm_with_recipe(
                input.tribe_id,
                kind,
                rid,
                workers,
                wage,
                AUTO_FIRM_CAPITAL,
            );
            if let Some(f) = self.firms.iter_mut().find(|f| f.id == id) {
                f.owner = FirmOwner::Household(input.tribe_id);
                f.productivity = 1.0 + self
                    .tribes
                    .get(&input.tribe_id)
                    .map(|t| t.public_capital * 0.02)
                    .unwrap_or(0.0);
            }
            founded += 1;
        }
        founded
    }

    /// Settle one firm for an accounting period: withhold payroll tax, pay
    /// wages, buy missing inputs on the local market, produce, sell output,
    /// service debt, pay profit tax and dividends. All money moves through the
    /// ledger, so the conservation invariant still holds.
    pub fn settle_firm(&mut self, firm_id: u32, dt_days: f32) -> Option<FirmSettlement> {
        let idx = self.firm_index(firm_id)?;
        let dt = dt_days.clamp(0.0, 8.0);
        if dt <= 0.0 {
            return None;
        }
        let tribe_id = self.firms[idx].tribe_id;
        let recipe_id = self.firms[idx].recipe;
        let recipe = self.recipe(recipe_id)?.clone();
        let workers = self.firms[idx].workers;
        let wage = self.firms[idx].wage;
        let productivity = self.firms[idx].productivity.max(0.1);
        let firm_acc = AccountId::Firm(firm_id);
        let household = AccountId::Household(tribe_id);
        let treasury = AccountId::Treasury(tribe_id);

        // A firm with no buyer for its output still owes wages. If the
        // treasury is completely dry the whole local market is dormant, so the
        // firm stands idle rather than borrowing against certain losses.
        let treasury_liquid = self.treasury(tribe_id) >= money_from_units(1.0);
        if !treasury_liquid {
            return Some(FirmSettlement {
                firm_id,
                capacity: 0.0,
                batches: 0.0,
                input_short: false,
                ..FirmSettlement::default()
            });
        }

        // 1. Payroll with withholding.
        let payroll = (wage as f64 * workers as f64 * dt as f64).round() as Money;
        self.ensure_firm_liquidity(firm_id, payroll);
        let payroll_rate = self.tax_policy.payroll_rate.clamp(0.0, 0.9);
        let withheld = (payroll as f64 * payroll_rate as f64).round() as Money;
        let wages_paid = self.ledger.transfer(firm_acc, household, payroll - withheld);
        let tax_paid = self.ledger.transfer(firm_acc, treasury, withheld);
        if tax_paid > 0 {
            self.stats.taxes_collected = self.stats.taxes_collected.saturating_add(tax_paid);
            self.stats.income_tax = self.stats.income_tax.saturating_add(tax_paid);
            let t = self.ensure_tribe(tribe_id, 0.0);
            t.tax_income = t.tax_income.saturating_add(tax_paid);
            t.last_tax = t.last_tax.saturating_add(tax_paid);
        }

        // 2. Buy missing inputs at the local market price. Capacity is what
        // the workforce could run with full inputs; actual batches are capped
        // by whatever inputs are really available. A missing input is a
        // supply-chain bottleneck, not a silent zero.
        let labor = workers as f32 * productivity * dt;
        let capacity = (labor / recipe.labor_days.max(0.01)).max(0.0);
        let mut inventory = self.firms[idx].inventory.clone();
        let mut input_cost = 0;
        for (item, per_batch) in recipe.inputs.clone() {
            let need = per_batch * capacity;
            let missing = (need - inventory.amount(item)).max(0.0);
            if missing <= 0.0 {
                continue;
            }
            let buy_price = self.price(tribe_id, item) * 1.04;
            let cash_needed = money_from_units(missing * buy_price);
            self.ensure_firm_liquidity(firm_id, cash_needed);
            let (got, paid) =
                self.buy_from_market_ex(tribe_id, firm_acc, &mut inventory, item, missing);
            input_cost += paid;
            if got <= 0.0 {
                break;
            }
        }
        let batches = recipe.max_batches(&inventory, labor);
        let input_short = batches + 1e-3 < capacity;

        // 3. Produce.
        let produced = recipe.execute(&mut inventory, batches);

        // 4. Sell output; revenue comes from the market's cash buyer. The
        // exact cents received are returned, not re-estimated from the price.
        let (sold, revenue) =
            self.sell_to_market_ex(tribe_id, firm_acc, &mut inventory, recipe.output, produced);

        // 5. Book the operating result. Gross payroll (net wages + withheld
        // tax) is a real cost to the firm.
        let payroll_paid = wages_paid.max(0).saturating_add(tax_paid.max(0));
        let gross_profit = revenue - input_cost - payroll_paid;
        let cash = self.firm_cash(firm_id);
        let utilization = if capacity > 1e-4 {
            (batches / capacity).clamp(0.0, 1.0)
        } else {
            0.0
        };
        {
            let f = &mut self.firms[idx];
            f.inventory = inventory;
            f.profit_last = gross_profit;
            f.revenue_last = revenue;
            f.cost_last = input_cost.saturating_add(payroll_paid);
            f.capacity_used = utilization;
            f.input_short = input_short;
            if gross_profit < 0 {
                f.loss_streak = f.loss_streak.saturating_add(1);
            } else {
                f.loss_streak = 0;
            }
            f.output_sold += sold;
            f.equity = f.capital + cash - f.debt;
        }
        self.stats.wages_paid = self.stats.wages_paid.saturating_add(wages_paid.max(0));
        if gross_profit >= 0 {
            self.stats.profits = self.stats.profits.saturating_add(gross_profit);
        } else {
            self.stats.losses = self.stats.losses.saturating_add(-gross_profit);
        }
        if input_short {
            self.stats.input_shortages = self.stats.input_shortages.saturating_add(1);
        }
        self.stats.chain_output += produced;
        self.stats.goods_crafted += produced;
        {
            let t = self.ensure_tribe(tribe_id, 0.0);
            t.wages_paid = t.wages_paid.saturating_add(wages_paid.max(0));
        }

        // 6. Debt, profit tax and distribution.
        let debt = self.service_debt(firm_id, dt);
        let profit_tax = self.tax_firm_profit(firm_id, self.tax_policy.profit_rate);
        let dividend = self.pay_dividend(firm_id, self.tax_policy.dividend_share);
        let cash_after = self.firm_cash(firm_id);
        let f = &mut self.firms[idx];
        f.equity = f.capital + cash_after - f.debt;
        Some(FirmSettlement {
            firm_id,
            produced,
            sold,
            revenue,
            input_cost,
            wages_paid: wages_paid.max(0),
            payroll_tax: tax_paid,
            profit: gross_profit,
            profit_tax,
            dividend,
            interest: debt.interest_paid,
            defaulted: debt.defaulted,
            capacity,
            batches,
            input_short,
        })
    }

    /// Liquidate a firm that cannot pay its workers or service its debts.
    /// Inventory is sold to the local market, cash goes to the bank up to the
    /// outstanding principal, the rest is written off, and any residual cash
    /// returns to the owner. Nothing is minted in the process.
    pub fn bankrupt_firm(&mut self, firm_id: u32) -> Option<BankruptcyReport> {
        let idx = self.firm_index(firm_id)?;
        let tribe_id = self.firms[idx].tribe_id;
        let firm_acc = AccountId::Firm(firm_id);
        let bank = AccountId::Bank(tribe_id);
        self.ledger.open(bank);

        // 1. Realise inventory at the market's bid. Cargo the market cannot
        // pay for is physically lost.
        let mut inventory = self.firms[idx].inventory.clone();
        let items: Vec<(ItemId, f32)> = inventory.iter().collect();
        let mut liquidated = 0.0;
        let mut lost = 0.0;
        for (item, qty) in items {
            let (sold, _) = self.sell_to_market_ex(tribe_id, firm_acc, &mut inventory, item, qty);
            liquidated += sold;
            lost += (qty - sold).max(0.0);
        }

        // 2. Creditors first.
        let debt = self.firms[idx].debt.max(0);
        let cash = self.firm_cash(firm_id).max(0);
        let to_bank = cash.min(debt);
        let paid = self.ledger.transfer(firm_acc, bank, to_bank);
        let written = debt.saturating_sub(paid);

        // 3. Residual equity returns to the owner; the firm account is closed
        // at zero.
        let residual = self.firm_cash(firm_id).max(0);
        if residual > 0 {
            let owner = self.firms[idx].owner.account();
            self.ledger.transfer(firm_acc, owner, residual);
        }

        {
            let f = &mut self.firms[idx];
            f.debt = 0;
            f.arrears = 0;
            f.loan_days_left = 0.0;
            f.bankrupt = true;
            f.last_default = written > 0;
            f.inventory = Inventory::new(f.inventory.capacity);
            f.equity = 0;
        }
        if written > 0 {
            let credit = &mut self.ensure_tribe(tribe_id, 0.0).credit;
            credit.observe_default(written);
            credit.lending_rate = (credit.lending_rate + 0.04).clamp(0.01, 0.75);
            self.stats.loan_defaults = self.stats.loan_defaults.saturating_add(1);
        }
        self.stats.bankruptcies = self.stats.bankruptcies.saturating_add(1);
        let workers = self.firms[idx].workers;
        let report = BankruptcyReport {
            firm_id,
            tribe_id,
            debt_written_off: written,
            cash_to_creditors: paid,
            inventory_liquidated: liquidated,
            inventory_lost: lost,
            workers,
        };
        self.firms.remove(idx);
        Some(report)
    }

    /// Fail firms with sustained losses, no liquidity and no realistic path to
    /// solvency. Called once per tribe after settlement.
    pub fn process_bankruptcies(&mut self, tribe_id: u32) -> Vec<BankruptcyReport> {
        let mut doomed: Vec<u32> = self
            .firms
            .iter()
            .filter(|f| f.tribe_id == tribe_id && !f.bankrupt)
            .filter(|f| {
                let cash = self.ledger.balance(AccountId::Firm(f.id)).max(0);
                let payroll = f.payroll(1.0);
                (f.loss_streak >= 4 && f.equity < 0)
                    || (f.loss_streak >= 8 && cash < payroll && f.equity < payroll)
            })
            .map(|f| f.id)
            .collect();
        doomed.sort_unstable();
        doomed
            .into_iter()
            .filter_map(|id| self.bankrupt_firm(id))
            .collect()
    }

    /// Settle every firm in a tribe, in id order.
    pub fn settle_tribe_firms(&mut self, tribe_id: u32, dt_days: f32) -> Vec<FirmSettlement> {
        let mut ids: Vec<u32> = self
            .firms
            .iter()
            .filter(|f| f.tribe_id == tribe_id)
            .map(|f| f.id)
            .collect();
        ids.sort_unstable();
        ids.into_iter()
            .filter_map(|id| self.settle_firm(id, dt_days))
            .collect()
    }

    /// Treasury-funded public works. Revenue is transferred to the household
    /// sector as public employment, adds real public capital and creates
    /// market demand for goods/tools. Returns the amount spent.
    pub fn run_public_works(&mut self, tribe_id: u32, dt_days: f32) -> Money {
        let dt = dt_days.clamp(0.0, 8.0);
        let share = self.tax_policy.public_works_rate.clamp(0.0, 0.9);
        let treasury = self.treasury(tribe_id).max(0);
        let reserve = money_from_units(5.0);
        if treasury <= reserve || dt <= 0.0 {
            return 0;
        }
        let budget = money_from_units(money_to_units(treasury - reserve) * share * 0.25 * dt);
        let spend = budget.min(treasury - reserve).max(0);
        if spend <= 0 {
            return 0;
        }
        let paid = self.ledger.transfer(
            AccountId::Treasury(tribe_id),
            AccountId::Household(tribe_id),
            spend,
        );
        let units = money_to_units(paid);
        {
            let t = self.ensure_tribe(tribe_id, 0.0);
            t.public_spending = t.public_spending.saturating_add(paid);
            t.public_capital = (t.public_capital + units * 0.06).min(50.0);
            let market = &mut t.market;
            market.record_demand(ITEM_GOODS, units * 0.15);
            market.record_demand(ITEM_TOOLS, units * 0.06);
            market.record_demand(ITEM_FOOD, units * 0.05);
        }
        self.stats.public_investment = self.stats.public_investment.saturating_add(paid);
        paid
    }

    /// Advance firm production and payroll. Wages that cannot be paid are not
    /// created; the firm simply underpays for the day.
    pub fn run_firms(&mut self, dt_days: f32) -> f32 {
        let mut produced_total = 0.0;
        for i in 0..self.firms.len() {
            let recipe = self.firms[i].recipe;
            let Some(recipe) = self.recipe(recipe).cloned() else {
                continue;
            };
            let produced = self.firms[i].produce(&recipe, dt_days);
            produced_total += produced;
            if produced > 0.0 {
                let tribe_id = self.firms[i].tribe_id;
                let item = recipe.output;
                let taken = self.firms[i].inventory.take(item, produced);
                let market = &mut self.ensure_tribe(tribe_id, 0.0).market;
                market.stock.add(item, taken);
                market.record_supply(item, taken);
            }
        }
        self.stats.goods_crafted += produced_total;
        produced_total
    }

    // -- trade routes -------------------------------------------------------

    pub fn plan_route(&mut self, from_tribe: u32, to_tribe: u32, item: ItemId) -> Option<u32> {
        if from_tribe == to_tribe || self.routes.len() >= 64 {
            return None;
        }
        if self.is_blockaded(from_tribe, to_tribe) {
            return None;
        }
        let from_price = self.price(from_tribe, item);
        let to_price = self.price(to_tribe, item);
        if to_price < from_price * 1.10 || from_price <= 0.0 {
            return None;
        }
        let available = self
            .tribes
            .get(&from_tribe)?
            .market
            .stock
            .amount(item)
            .floor();
        if available < 1.0 {
            return None;
        }
        let quantity = available.min(8.0);
        let unit_price = (from_price + to_price) * 0.5;
        let tariff_rate = self.tax_policy.tariff_rate.clamp(0.0, 0.5);
        // The importing side buys at the mid price and can resell at the local
        // bid after paying the duty; refuse routes whose margin is negative.
        let expected_margin = money_from_units(
            quantity * (to_price * 0.96 - unit_price) - quantity * unit_price * tariff_rate,
        );
        if expected_margin <= 0 {
            return None;
        }
        if self.treasury(to_tribe) < money_from_units(quantity * unit_price) {
            return None;
        }
        let id = self.next_route_id;
        self.next_route_id += 1;
        let transport = self
            .tribes
            .get(&from_tribe)
            .map(|t| t.transport_mult.clamp(0.5, 2.0))
            .unwrap_or(1.0);
        let risk = self.route_risk(from_tribe, to_tribe);
        self.routes.push(TradeRoute {
            id,
            from_tribe,
            to_tribe,
            item,
            quantity,
            unit_price,
            days_left: 8.0 * transport,
            trips_left: 1,
            active: true,
            risk,
            tariff_rate,
            expected_margin,
        });
        Some(id)
    }

    pub fn execute_route(&mut self, route_index: usize) -> Option<RouteReport> {
        let route = self.routes.get(route_index)?.clone();
        if !route.active {
            return None;
        }
        // Risk is a real roll: a lost fraction of the cargo never arrives and
        // is destroyed. No goods and no payment are invented to cover it.
        let roll = self.rng.gen::<f32>();
        let lost_fraction = if roll < route.risk {
            0.35 + self.rng.gen::<f32>() * 0.50
        } else {
            0.0
        };
        let available = self
            .tribes
            .get(&route.from_tribe)?
            .market
            .stock
            .amount(route.item);
        let loaded = available.min(route.quantity);
        if loaded <= 0.0 {
            return None;
        }
        let delivered = loaded * (1.0 - lost_fraction);
        let lost = loaded - delivered;
        let gross = money_from_units(delivered * route.unit_price);
        let tariff = ((gross as f64) * route.tariff_rate as f64).round() as Money;
        let net = gross.saturating_sub(tariff);
        let treasury_to = AccountId::Treasury(route.to_tribe);
        let treasury_from = AccountId::Treasury(route.from_tribe);
        if net > 0 && self.ledger.balance(treasury_to) < net {
            return None;
        }
        if net > 0 && self.ledger.transfer(treasury_to, treasury_from, net) != net {
            return None;
        }

        let source_market = &mut self.ensure_tribe(route.from_tribe, 0.0).market;
        source_market.stock.take(route.item, loaded);
        source_market.record_demand(route.item, loaded);
        let dest_market = &mut self.ensure_tribe(route.to_tribe, 0.0).market;
        if delivered > 0.0 {
            dest_market.stock.add(route.item, delivered);
            dest_market.record_supply(route.item, delivered);
        }
        if tariff > 0 {
            let t = self.ensure_tribe(route.to_tribe, 0.0);
            t.tax_tariff = t.tax_tariff.saturating_add(tariff);
            t.last_tax = t.last_tax.saturating_add(tariff);
            self.stats.taxes_collected = self.stats.taxes_collected.saturating_add(tariff);
            self.stats.tariffs = self.stats.tariffs.saturating_add(tariff);
        }
        self.stats.route_trades += 1;
        self.stats.market_volume += delivered;
        self.stats.cargo_lost += lost;
        if lost > 0.0 {
            self.ensure_tribe(route.to_tribe, 0.0).cargo_lost += lost;
        }
        let local_bid = self.price(route.to_tribe, route.item) * 0.96;
        let margin = money_from_units(delivered * local_bid) - net;
        self.stats.route_margin = self.stats.route_margin.saturating_add(margin);

        if let Some(r) = self.routes.get_mut(route_index) {
            r.trips_left = r.trips_left.saturating_sub(1);
            if r.trips_left == 0 {
                r.active = false;
            }
        }
        Some(RouteReport {
            route_id: route.id,
            from_tribe: route.from_tribe,
            to_tribe: route.to_tribe,
            item: route.item,
            quantity: delivered,
            money: net,
            completed: true,
            tariff,
            lost,
            risk: route.risk,
            margin,
        })
    }

    pub fn step_routes(&mut self, dt_days: f32) -> Vec<RouteReport> {
        let mut reports = Vec::new();
        let mut finished = Vec::new();
        for i in 0..self.routes.len() {
            if !self.routes[i].active {
                continue;
            }
            self.routes[i].days_left -= dt_days;
            if self.routes[i].days_left <= 0.0 {
                match self.execute_route(i) {
                    Some(report) => {
                        reports.push(report);
                        if !self.routes[i].active {
                            finished.push(i);
                        }
                    }
                    // A route that cannot be paid for or has no stock is
                    // abandoned instead of retrying forever.
                    None => {
                        self.routes[i].active = false;
                        finished.push(i);
                    }
                }
            }
        }
        for i in finished.into_iter().rev() {
            self.routes.remove(i);
        }
        reports
    }

    // -- main step ----------------------------------------------------------

    /// Observe village production/consumption, move prices, seed merchant
    /// stock, and run trade routes. Returns human-readable events for the
    /// civilization log.
    pub fn step(&mut self, inputs: &[TribeEconomyInput], dt_days: f32, year: f64) -> Vec<String> {
        let dt = dt_days.clamp(0.0, 8.0);
        if dt <= 0.0 {
            return Vec::new();
        }
        // Price dynamics are clamped for stability, but inflation is a rate
        // over the *real* interval between samples. Annualising by the clamped
        // 8-day step would report a 450% rate for a stable economy during
        // fast-forward, where one call can cover a whole year.
        let elapsed_days = if dt_days.is_finite() {
            dt_days.max(dt).max(0.05)
        } else {
            dt
        };
        let mut events = Vec::new();
        for input in inputs {
            let t = self.ensure_tribe(input.tribe_id, input.tax_rate);
            t.population = input.population;
            t.tax_rate = input.tax_rate.clamp(0.0, 1.0);
            t.food_security =
                input.food_stock / (input.population.max(1) as f32 * 0.07 * 30.0 + 1.0);
            t.food_security = t.food_security.clamp(0.0, 3.0);
            t.transport_mult = input.transport_cost.clamp(0.5, 2.0);
            t.center_x = input.center_x;
            t.center_y = input.center_y;
        }

        for input in inputs {
            let pop = input.population.max(1) as f32;
            let era_mult = 1.0 + input.era as f32 * 0.22;
            // Roads/power/telecom reduce transaction and spoilage losses; a
            // connected market can move more real goods per day.
            let infra_prod = (1.0
                + input.road_quality * 0.12
                + input.power_coverage * 0.18
                + input.telecom_coverage * 0.05
                + self
                    .tribes
                    .get(&input.tribe_id)
                    .map(|t| t.public_capital * 0.005)
                    .unwrap_or(0.0))
                .clamp(0.8, 1.6);
            let infra_trade = input.trade_multiplier.clamp(0.5, 2.5);
            let war_demand = if input.at_war { 0.06 } else { 0.0 };
            let promise = if input.goods_stock < 5.0 {
                pop * 0.010
            } else {
                0.0
            };
            let food_supply = (input.agri_food_supply.max(0.0) * 1.10
                + input.farms as f32 * 0.15 * era_mult
                + pop * 0.004
                + input.food_stock.max(0.0) * 0.003)
                * infra_prod
                * infra_trade;
            let food_demand = pop * 0.055 + input.workshops as f32 * 0.01 + 0.2 + promise;
            let wood_supply = (pop * 0.012 + 0.05 + input.wood_stock.max(0.0) * 0.002)
                * (1.0 + input.road_quality * 0.06);
            let wood_demand = input.workshops as f32 * 0.30 + input.labs as f32 * 0.05;
            let ore_supply = pop * 0.009
                + 0.02
                + input.ore_stock.max(0.0) * 0.002
                + input.materials.max(0.0) * 0.0005;
            let ore_demand =
                input.workshops as f32 * 0.22 + input.labs as f32 * 0.12 + war_demand * 0.5;
            let goods_supply = (input.workshops as f32 * 0.20 * era_mult
                + input.labs as f32 * 0.16)
                * infra_prod
                * infra_trade;
            let goods_demand = pop * 0.014 + input.markets as f32 * 0.08 + war_demand;
            let tools_supply = input.workshops as f32 * 0.06 * (1.0 + input.power_coverage * 0.1);
            let tools_demand = pop * 0.004 + input.workshops as f32 * 0.01 + war_demand;

            let market = &mut self.ensure_tribe(input.tribe_id, input.tax_rate).market;
            market.record_supply(ITEM_FOOD, food_supply * dt);
            market.record_demand(ITEM_FOOD, food_demand * dt);
            market.record_supply(ITEM_WOOD, wood_supply * dt);
            market.record_demand(ITEM_WOOD, wood_demand * dt);
            market.record_supply(ITEM_ORE, ore_supply * dt);
            market.record_demand(ITEM_ORE, ore_demand * dt);
            market.record_supply(ITEM_GOODS, goods_supply * dt);
            market.record_demand(ITEM_GOODS, goods_demand * dt);
            market.record_supply(ITEM_TOOLS, tools_supply * dt);
            market.record_demand(ITEM_TOOLS, tools_demand * dt);

            // Merchant aggregators hold a small part of each flow so trade
            // routes have physical goods to move. Infrastructure raises the
            // share that reaches the market rather than creating goods.
            let stock_gain = (infra_trade - 1.0).max(0.0).min(0.6) + 1.0;
            market.stock.add(ITEM_FOOD, food_supply * dt * 0.02 * stock_gain);
            market.stock.add(ITEM_WOOD, wood_supply * dt * 0.02 * stock_gain);
            market.stock.add(ITEM_ORE, ore_supply * dt * 0.02);
            market.stock.add(ITEM_GOODS, goods_supply * dt * 0.03 * stock_gain);
            market.stock.add(ITEM_TOOLS, tools_supply * dt * 0.03);
            // A small share of physical village stock reaches the merchant
            // market, so recipe-driven processors have real inputs to buy.
            market.stock.add(ITEM_WOOD, input.wood_stock.max(0.0) * 0.01);
            market.stock.add(ITEM_ORE, input.ore_stock.max(0.0) * 0.01);
            market.stock.add(ITEM_GOODS, input.goods_stock.max(0.0) * 0.01);
        }

        // Recipe-driven production chains. Every data recipe that transforms
        // inputs gets at most one processor firm per tribe, then each firm is
        // settled against the same market: it buys inputs, produces, sells its
        // output, services debt and pays taxes. Appending a recipe to the data
        // pack therefore activates a new economic link without engine edits.
        for input in inputs {
            self.ensure_chain_firms(input);
        }
        for input in inputs {
            let settlements = self.settle_tribe_firms(input.tribe_id, dt);
            let mut defaulted = 0u32;
            let mut output = 0.0f32;
            let mut blocked = 0u32;
            for s in &settlements {
                if s.defaulted {
                    defaulted += 1;
                }
                if s.input_short {
                    blocked += 1;
                }
                output += s.produced;
            }
            if defaulted > 0 {
                events.push(format!(
                    "{} firms defaulted on bank credit ({} written off)",
                    input.tribe_id,
                    self.credit_report(input.tribe_id).defaults
                ));
            }
            if blocked > 0 {
                events.push(format!(
                    "{} firms ran short of inputs; production was capped",
                    blocked
                ));
            }
            if output >= 25.0 {
                events.push(format!(
                    "{} workshops processed {:.0} units through supply chains",
                    input.tribe_id, output
                ));
            }
            // Sustained losses and no liquidity end in liquidation, not an
            // ever-growing loan.
            let failures = self.process_bankruptcies(input.tribe_id);
            for b in failures {
                events.push(format!(
                    "Firm {} bankrupt: {:.0} units liquidated, {:.1} wealth written off, {} workers idle",
                    b.firm_id,
                    b.inventory_liquidated,
                    money_to_units(b.debt_written_off),
                    b.workers
                ));
            }
        }
        for input in inputs {
            self.run_public_works(input.tribe_id, dt);
        }

        // Wages observed by the market, and the resulting cost of one unit of
        // each recipe output. Prices then respond to both supply/demand and
        // real production costs.
        for input in inputs {
            let wage_level = self.average_wage_units(input.tribe_id);
            if let Some(t) = self.tribes.get_mut(&input.tribe_id) {
                t.wage_level = wage_level;
            }
        }
        let costs: BTreeMap<u32, BTreeMap<ItemId, f32>> = inputs
            .iter()
            .map(|input| (input.tribe_id, self.unit_costs(input.tribe_id)))
            .collect();

        for t in self.tribes.values_mut() {
            let empty = BTreeMap::new();
            let unit_costs = costs.get(&t.tribe_id).unwrap_or(&empty);
            let moved = t.market.step_with_costs(dt, unit_costs);
            for (item, before, after) in moved {
                if after > before * 1.12 || after < before * 0.88 {
                    t.last_price_move = Some((item, before, after));
                }
            }
            // Basket index and annualised inflation from the prices that were
            // actually charged, not from an authored trend.
            let cpi = {
                let mut value = 0.0f64;
                let mut reference = 0.0f64;
                for (item, book) in &t.market.books {
                    let base = self.registry.base_price(*item).max(0.01) as f64;
                    value += book.price as f64 * base;
                    reference += base * base;
                }
                if reference > 0.0 {
                    (value / reference) as f32
                } else {
                    1.0
                }
            };
            let prev = if t.cpi > 0.0 { t.cpi } else { 1.0 };
            t.cpi_prev = prev;
            t.cpi = cpi;
            let instant = ((cpi / prev) - 1.0) * (365.0 / elapsed_days);
            let damped = instant.clamp(-0.95, 9.0);
            t.inflation = (t.inflation * 0.7 + damped * 0.3).clamp(-0.95, 9.0);
        }
        for t in self.tribes.values() {
            if let Some((item, before, after)) = t.last_price_move {
                let stressed = t
                    .market
                    .book(item)
                    .map(|b| b.is_stressed())
                    .unwrap_or(false);
                if stressed && (after - before).abs() > (before * 0.05).max(0.02) {
                    events.push(format!(
                        "{} prices {:.2} -> {:.2} ({})",
                        self.registry.get(item).name,
                        before,
                        after,
                        t.market.stock.amount(item).round()
                    ));
                }
            }
        }

        let reports = self.step_routes(dt);
        for r in reports {
            if r.lost > 0.0 {
                events.push(format!(
                    "Caravan lost {:.0} {} in transit (risk {:.0}%)",
                    r.lost,
                    self.registry.get(r.item).name,
                    r.risk * 100.0
                ));
            }
            events.push(format!(
                "Trade route {} -> {}: {:.0} {} for {:.1} wealth, tariff {:.2}",
                r.from_tribe,
                r.to_tribe,
                r.quantity,
                self.registry.get(r.item).name,
                money_to_units(r.money),
                money_to_units(r.tariff)
            ));
        }

        // Plan one new route every few days when a genuine price gap exists.
        let pairs: Vec<(u32, u32)> = {
            let ids: Vec<u32> = self.tribes.keys().copied().collect();
            let mut pairs = Vec::new();
            for (i, a) in ids.iter().enumerate() {
                for b in ids.iter().skip(i + 1) {
                    pairs.push((*a, *b));
                }
            }
            pairs
        };
        let ready: Vec<u32> = self
            .tribes
            .iter_mut()
            .filter_map(|(id, t)| {
                t.route_cooldown -= dt;
                if t.route_cooldown <= 0.0 {
                    t.route_cooldown = 30.0 + self.rng.gen_range(0.0..20.0);
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        let items = [ITEM_FOOD, ITEM_WOOD, ITEM_ORE, ITEM_GOODS, ITEM_TOOLS];
        for from in ready {
            for (a, b) in &pairs {
                let (from_tribe, to_tribe) = if *a == from {
                    (*a, *b)
                } else if *b == from {
                    (*b, *a)
                } else {
                    continue;
                };
                if self.is_blockaded(from_tribe, to_tribe) {
                    continue;
                }
                for item in items {
                    if self.plan_route(from_tribe, to_tribe, item).is_some() {
                        events.push(format!(
                            "Merchants open a {} route: {} -> {}",
                            self.registry.get(item).name,
                            from_tribe,
                            to_tribe
                        ));
                        break;
                    }
                }
            }
        }

        for e in &events {
            self.push_log(year, e.clone());
        }
        debug_assert!(self.ledger.audit(), "economy ledger audit failed");
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excess_demand_raises_price_and_excess_supply_lowers_it() {
        let mut book = PriceBook::new(ITEM_FOOD, 1.0);
        let start = book.price;
        for _ in 0..6 {
            book.record_supply(4.0);
            book.record_demand(24.0);
            book.step(1.0);
        }
        let high = book.price;
        assert!(high > start * 1.15, "expected inflation, got {}", high);

        for _ in 0..8 {
            book.record_supply(30.0);
            book.record_demand(3.0);
            book.step(1.0);
        }
        assert!(
            book.price < high * 0.92,
            "expected deflation below {}, got {}",
            high,
            book.price
        );
        assert!(book.price >= book.base_price * 0.25);
    }

    #[test]
    fn market_trades_move_goods_and_money_without_creating_money() {
        let mut economy = Economy::new(7);
        let tribe = 1;
        economy.ensure_tribe(tribe, 0.2);
        economy.ledger.mint(AccountId::Treasury(tribe), 3_000);
        let seller = AccountId::Being(11);
        let buyer = AccountId::Being(12);
        economy.ledger.mint(buyer, 500);

        let mut seller_inv = Inventory::default();
        seller_inv.add(ITEM_GOODS, 20.0);
        let sold = economy.sell_to_market(tribe, seller, &mut seller_inv, ITEM_GOODS, 10.0);
        assert!(sold > 5.0);
        assert!(economy.ledger.balance(seller) > 0);

        let mut buyer_inv = Inventory::default();
        let bought = economy.buy_from_market(tribe, buyer, &mut buyer_inv, ITEM_GOODS, 4.0);
        assert!(bought > 0.0);
        assert!(buyer_inv.amount(ITEM_GOODS) > 0.0);
        assert!(economy.ledger.check(), "ledger lost or created money");
        assert_eq!(economy.ledger.total(), economy.ledger.issued());
    }

    #[test]
    fn ledger_transfers_are_exactly_conserved() {
        let mut ledger = Ledger::default();
        let accounts = [
            AccountId::Treasury(1),
            AccountId::Firm(4),
            AccountId::Being(90),
            AccountId::Being(91),
            AccountId::Household(1),
        ];
        for a in accounts {
            ledger.mint(a, 250);
        }
        let supply = ledger.total();
        for i in 0..200 {
            let from = accounts[i % accounts.len()];
            let to = accounts[(i * 3 + 1) % accounts.len()];
            ledger.transfer(from, to, ((i * 37) % 130) as Money);
        }
        assert_eq!(ledger.total(), supply);
        assert!(ledger.check());
        let burned = ledger.burn(accounts[0], 75);
        assert_eq!(burned, 75);
        assert_eq!(ledger.total(), supply - 75);
        assert!(ledger.check());
    }

    #[test]
    fn recipe_consumes_inputs_and_produces_output() {
        let mut inv = Inventory::default();
        inv.add(ITEM_WOOD, 10.0);
        inv.add(ITEM_ORE, 5.0);
        let recipe = default_recipes()
            .into_iter()
            .find(|r| r.id == RecipeId::CraftGoods)
            .unwrap();
        let produced = recipe.execute(&mut inv, 3.0);
        assert!(produced > 0.0);
        assert_eq!(produced, 9.0);
        assert!((inv.amount(ITEM_WOOD) - 4.0).abs() < 1e-4);
        assert!((inv.amount(ITEM_ORE) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn firm_produces_and_pays_wages_from_its_own_cash() {
        let mut economy = Economy::new(3);
        economy.ensure_tribe(1, 0.1);
        let firm = economy.found_firm(1, FirmKind::Workshop, 4, 5, 1_000);
        let worker = AccountId::Being(42);
        let supply_before = economy.ledger.total();
        {
            let f = economy.firms.iter_mut().find(|f| f.id == firm).unwrap();
            f.inventory.add(ITEM_WOOD, 20.0);
            f.inventory.add(ITEM_ORE, 10.0);
        }
        let out = economy.run_firms(1.0);
        assert!(out > 0.0);
        let paid = economy.pay_wage(firm, worker, 100);
        assert_eq!(paid, 100);
        assert_eq!(economy.firm_cash(firm), 900);
        assert_eq!(economy.ledger.balance(worker), 100);
        assert_eq!(economy.ledger.total(), supply_before);
        assert!(economy.ledger.check());
    }

    #[test]
    fn item_registry_is_loaded_from_validated_content() {
        let registry = ItemRegistry::new();
        assert!(
            registry.len() >= 5,
            "base goods must remain; mods may append more"
        );
        assert_eq!(registry.get(ITEM_FOOD).name, "Food");
        assert_eq!(registry.get(ITEM_WOOD).class, ItemClass::RawMaterial);
        assert_eq!(registry.get(ITEM_TOOLS).class, ItemClass::Capital);
        assert_eq!(registry.def(ItemId(0)).unwrap().base_price, 1.0);
        assert_eq!(registry.def(ItemId(4)).unwrap().name, "Tools");
    }

    #[test]
    fn recipe_ids_match_the_data_pack_order() {
        let recipes = default_recipes();
        let by_id = |id| recipes.iter().find(|r| r.id == id).unwrap();
        assert_eq!(by_id(RecipeId::GrowFood).output, ITEM_FOOD);
        assert_eq!(by_id(RecipeId::CutWood).output, ITEM_WOOD);
        assert_eq!(by_id(RecipeId::MineOre).output, ITEM_ORE);
        assert_eq!(by_id(RecipeId::CraftGoods).output, ITEM_GOODS);
        assert_eq!(by_id(RecipeId::MakeTools).output, ITEM_TOOLS);
        assert_eq!(by_id(RecipeId::CraftGoods).inputs.len(), 2);
    }

    #[test]
    fn trade_route_moves_stock_and_money_between_markets() {
        let mut economy = Economy::new(11);
        economy.ensure_tribe(1, 0.1);
        economy.ensure_tribe(2, 0.1);
        economy.ledger.mint(AccountId::Treasury(1), 5_000);
        economy.ledger.mint(AccountId::Treasury(2), 5_000);
        // Cheap in tribe 1, scarce in tribe 2.
        for _ in 0..5 {
            economy
                .ensure_tribe(1, 0.1)
                .market
                .record_supply(ITEM_GOODS, 30.0);
            economy
                .ensure_tribe(1, 0.1)
                .market
                .record_demand(ITEM_GOODS, 3.0);
            economy
                .ensure_tribe(2, 0.1)
                .market
                .record_supply(ITEM_GOODS, 2.0);
            economy
                .ensure_tribe(2, 0.1)
                .market
                .record_demand(ITEM_GOODS, 30.0);
            economy.ensure_tribe(1, 0.1).market.step(1.0);
            economy.ensure_tribe(2, 0.1).market.step(1.0);
        }
        economy
            .ensure_tribe(1, 0.1)
            .market
            .stock
            .add(ITEM_GOODS, 10.0);
        let route = economy
            .plan_route(1, 2, ITEM_GOODS)
            .expect("price gap route");
        let idx = economy.routes.iter().position(|r| r.id == route).unwrap();
        let before_total = economy.ledger.total();
        let report = economy.execute_route(idx).expect("route executes");
        assert!(report.quantity > 0.0);
        assert!(report.money > 0);
        assert_eq!(economy.ledger.total(), before_total);
        assert!(economy.ensure_tribe(2, 0.1).market.stock.amount(ITEM_GOODS) > 0.0);
    }

    #[test]
    fn infrastructure_quality_increases_market_throughput_and_shortens_routes() {
        let base_input = TribeEconomyInput {
            tribe_id: 1,
            population: 120,
            tax_rate: 0.2,
            era: 4,
            farms: 6,
            workshops: 3,
            labs: 1,
            markets: 2,
            food_stock: 200.0,
            wood_stock: 80.0,
            ore_stock: 80.0,
            goods_stock: 40.0,
            materials: 60.0,
            at_war: false,
            ..TribeEconomyInput::default()
        };
        let mut poor = Economy::new(21);
        poor.step(&[base_input.clone()], 2.0, 1.0);
        let poor_volume = poor.market_volume(1);
        let poor_transport = poor.tribes.get(&1).unwrap().transport_mult;

        let good_input = TribeEconomyInput {
            road_quality: 1.0,
            water_coverage: 1.0,
            power_coverage: 1.0,
            telecom_coverage: 1.0,
            trade_multiplier: 1.6,
            transport_cost: 0.6,
            ..base_input
        };
        let mut good = Economy::new(21);
        good.step(&[good_input], 2.0, 1.0);
        let good_volume = good.market_volume(1);
        let good_transport = good.tribes.get(&1).unwrap().transport_mult;

        assert!(
            good_volume >= poor_volume,
            "infrastructure should not reduce throughput: {} vs {}",
            good_volume,
            poor_volume
        );
        assert!(
            good_transport < poor_transport,
            "infrastructure should shorten transport time: {} vs {}",
            good_transport,
            poor_transport
        );
    }

    #[test]
    fn agricultural_supply_is_stored_and_lowers_food_price() {
        let mut economy = Economy::new(23);
        let mut input = TribeEconomyInput {
            tribe_id: 1,
            population: 40,
            tax_rate: 0.2,
            era: 2,
            farms: 4,
            workshops: 1,
            labs: 0,
            markets: 1,
            food_stock: 20.0,
            agri_food_supply: 0.0,
            wood_stock: 5.0,
            ore_stock: 5.0,
            goods_stock: 5.0,
            materials: 10.0,
            at_war: false,
            ..TribeEconomyInput::default()
        };
        economy.step(std::slice::from_ref(&input), 1.0, 0.0);
        let before = economy.price(1, ITEM_FOOD);
        economy.record_agricultural_supply(1, 500.0, 20.0, 10.0, 5.0);
        assert!(economy.ensure_tribe(1, 0.2).market.stock.amount(ITEM_FOOD) > 10.0);
        input.agri_food_supply = 300.0;
        for _ in 0..12 {
            economy.step(std::slice::from_ref(&input), 1.0, 0.0);
        }
        let after = economy.price(1, ITEM_FOOD);
        assert!(
            after < before,
            "real food deliveries should lower the price: {} -> {}",
            before,
            after
        );
        assert!(economy.stats.food_grown >= 500.0);
    }

    // -- firm capital, credit and taxation ---------------------------------

    #[test]
    fn credit_market_charges_interest_and_keeps_the_ledger_balanced() {
        let mut economy = Economy::new(31);
        economy.ensure_tribe(1, 0.1);
        let firm = economy.found_firm(1, FirmKind::Workshop, 2, 120, 2_000);
        let supply_before = economy.ledger.issued();

        let terms = economy.borrow(firm, 1_000).expect("credit is available");
        assert_eq!(terms.amount, 1_000);
        assert!(terms.rate > 0.0, "interest rate must be positive");
        assert_eq!(economy.firms[0].debt, 1_000);
        assert_eq!(economy.firm_cash(firm), 3_000);
        // Lending creates a deposit through the banking sector.
        assert_eq!(economy.ledger.issued(), supply_before + 1_000);

        let expected =
            (1_000f64 * economy.firms[0].loan_rate as f64 * 30.0f64 / 365.0).round() as Money;
        let interest_before = economy.credit_report(1).interest_earned;
        let service = economy.service_debt(firm, 30.0);
        assert_eq!(service.interest_due, expected);
        assert_eq!(service.interest_paid, expected);
        assert!(!service.defaulted);
        assert_eq!(
            economy.ledger.balance(AccountId::Bank(1)),
            expected,
            "interest is paid to the bank"
        );
        assert_eq!(
            economy.credit_report(1).interest_earned - interest_before,
            expected
        );
        assert!(economy.ledger.check());
    }

    #[test]
    fn insolvent_firm_defaults_and_credit_conditions_tighten() {
        let mut economy = Economy::new(37);
        economy.ensure_tribe(1, 0.1);
        let firm = economy.found_firm(1, FirmKind::Workshop, 1, 0, 200);
        let terms = economy.borrow(firm, 1_000).expect("loan issued");
        // Spend the loan and stop servicing it.
        economy.ledger.transfer(
            AccountId::Firm(firm),
            AccountId::Treasury(1),
            economy.firm_cash(firm),
        );
        {
            let f = economy.firms.iter_mut().find(|f| f.id == firm).unwrap();
            f.loan_rate = 0.30;
            f.loan_days_left = 0.0;
        }
        let rate_before = economy.credit_report(1).lending_rate;
        let service = economy.service_debt(firm, 365.0);
        assert!(service.defaulted, "zero-cash overdue firm should default");
        assert_eq!(service.written_off, 1_000);
        assert_eq!(economy.firms[0].debt, 0);
        let report = economy.credit_report(1);
        assert_eq!(report.defaults, 1);
        assert!(report.written_off >= 1_000);
        assert!(
            report.lending_rate > rate_before,
            "a default should raise the tribal lending rate: {} -> {}",
            rate_before,
            report.lending_rate
        );
        assert!(economy.ledger.check());
        assert_eq!(terms.amount, 1_000);
    }

    #[test]
    fn profit_and_payroll_taxes_reach_the_treasury() {
        let mut economy = Economy::new(41);
        economy.ensure_tribe(1, 0.2);
        let firm = economy.found_firm(1, FirmKind::Farm, 2, 100, 1_000);
        {
            let f = economy.firms.iter_mut().find(|f| f.id == firm).unwrap();
            f.profit_last = 1_000;
        }
        let treasury_before = economy.treasury(1);
        let paid = economy.tax_firm_profit(firm, 0.20);
        assert_eq!(paid, 200);
        assert_eq!(economy.treasury(1), treasury_before + 200);
        assert_eq!(economy.stats.profit_tax, 200);
        assert_eq!(economy.tribes[&1].tax_profit, 200);

        // A settlement withholds payroll tax from gross wages.
        let settlement = economy.settle_firm(firm, 1.0).expect("firm settles");
        assert_eq!(settlement.wages_paid, 184, "net wage after 8% withholding");
        assert_eq!(settlement.payroll_tax, 16);
        assert!(economy.stats.income_tax >= 16);
        assert_eq!(economy.tribes[&1].tax_income, 16);
        assert!(economy.ledger.check());
    }

    #[test]
    fn treasury_funds_public_works_and_raises_public_capital() {
        let mut economy = Economy::new(43);
        economy.ensure_tribe(1, 0.2);
        economy.ledger.mint(AccountId::Treasury(1), 20_000);
        let household_before = economy.ledger.balance(AccountId::Household(1));
        let spent = economy.run_public_works(1, 1.0);
        assert!(spent > 0);
        assert_eq!(
            economy.ledger.balance(AccountId::Household(1)),
            household_before + spent
        );
        assert!(economy.tribes[&1].public_capital > 0.0);
        assert_eq!(economy.tribes[&1].public_spending, spent);
        assert_eq!(economy.stats.public_investment, spent);
        let demand = economy.tribes[&1]
            .market
            .book(ITEM_GOODS)
            .map(|b| b.demand)
            .unwrap_or(0.0);
        assert!(demand > 0.0, "public procurement should add market demand");
        assert!(economy.ledger.check());
    }

    #[test]
    fn recipe_chain_is_data_driven_and_produces_through_market_stages() {
        let mut economy = Economy::new(47);
        economy.ensure_tribe(1, 0.1);
        // A new recipe as it would appear after appending to recipes.json:
        // goods + ore -> tools. The engine must schedule it after the goods
        // recipe and found a firm for it with no code changes.
        economy.recipes.push(Recipe {
            id: RecipeId(999),
            name: "Assemble tools".to_string(),
            output: ITEM_TOOLS,
            output_qty: 2.0,
            inputs: vec![(ITEM_GOODS, 2.0), (ITEM_ORE, 1.0)],
            labor_days: 1.0,
        });
        let order = economy.production_order();
        let craft_pos = order.iter().position(|r| *r == RecipeId::CraftGoods).unwrap();
        let assemble_pos = order.iter().position(|r| *r == RecipeId(999)).unwrap();
        assert!(
            assemble_pos > craft_pos,
            "downstream recipe must sort after its supplier: {:?}",
            order
        );

        let input = TribeEconomyInput {
            tribe_id: 1,
            population: 80,
            era: 2,
            workshops: 2,
            markets: 1,
            ..TribeEconomyInput::default()
        };
        // Upstream inputs are already on the market, which is what the chain
        // founder checks before it commits capital.
        {
            let t = economy.ensure_tribe(1, 0.1);
            t.market.stock.add(ITEM_WOOD, 100.0);
            t.market.stock.add(ITEM_ORE, 100.0);
            t.market.stock.add(ITEM_GOODS, 20.0);
        }
        economy.ledger.mint(AccountId::Treasury(1), 200_000);
        economy.ensure_chain_firms(&input);
        assert!(economy
            .firms
            .iter()
            .any(|f| f.tribe_id == 1 && f.recipe == RecipeId::CraftGoods));
        let assemble_firm = economy
            .firms
            .iter()
            .find(|f| f.tribe_id == 1 && f.recipe == RecipeId(999))
            .map(|f| f.id)
            .expect("new data recipe activated a firm");

        // Stage 1: raw wood/ore -> goods on the market.
        let craft_firm = economy
            .firms
            .iter()
            .find(|f| f.tribe_id == 1 && f.recipe == RecipeId::CraftGoods)
            .unwrap()
            .id;
        economy.settle_firm(craft_firm, 1.0);
        let goods_after_craft = economy.ensure_tribe(1, 0.1).market.stock.amount(ITEM_GOODS);
        assert!(goods_after_craft > 0.0, "stage one must put goods on the market");

        // Stage 2: those goods are bought as an input and become tools.
        let tools_before = economy.ensure_tribe(1, 0.1).market.stock.amount(ITEM_TOOLS);
        economy.settle_firm(assemble_firm, 1.0);
        let tools_after = economy.ensure_tribe(1, 0.1).market.stock.amount(ITEM_TOOLS);
        assert!(
            tools_after > tools_before,
            "downstream firm must transform goods into tools: {} -> {}",
            tools_before,
            tools_after
        );
        assert!(economy.ledger.check());
    }

    #[test]
    fn firm_sector_readout_exposes_capital_credit_and_profit() {
        let mut economy = Economy::new(53);
        economy.ensure_tribe(1, 0.1);
        let firm = economy.found_firm(1, FirmKind::Toolworks, 3, 150, 1_500);
        economy.borrow(firm, 500);
        economy
            .firms
            .iter_mut()
            .find(|f| f.id == firm)
            .unwrap()
            .profit_last = 240;
        let stats = economy.firm_sector_stats(1);
        assert_eq!(stats.firms, 1);
        assert_eq!(stats.workers, 3);
        assert_eq!(stats.debt, 500);
        assert_eq!(stats.capital, 1_500);
        assert_eq!(stats.profit_last, 240);
        assert!(stats.lending_rate > 0.0);
        let credit = economy.credit_report(1);
        assert_eq!(credit.credit_issued, 500);
        assert!(credit.lending_rate >= credit.base_rate);
    }

    // -- dynamic prices, costs and inflation --------------------------------

    #[test]
    fn production_cost_is_passed_through_into_prices() {
        let mut book = PriceBook::new(ITEM_GOODS, 2.6);
        let start = book.price;
        for _ in 0..12 {
            book.record_supply(5.0);
            book.record_demand(5.0);
            book.step_with_cost(1.0, 3.8);
        }
        assert!(
            book.price > start * 1.05,
            "cost push should raise price: {} -> {}",
            start,
            book.price
        );
        assert_eq!(book.unit_cost, 3.8);
        assert!(book.inflation > 0.0 || book.price > start);
    }

    #[test]
    fn unit_costs_reflect_local_wages_and_input_prices() {
        let mut economy = Economy::new(59);
        economy.ensure_tribe(1, 0.1);
        economy.found_firm(1, FirmKind::Workshop, 4, 200, 2_000);
        let costs = economy.unit_costs(1);
        let goods = costs.get(&ITEM_GOODS).copied().expect("goods cost");
        // Craft goods: 1 labour day * 2.0 wage + 2 wood * 0.8 + 1 ore * 1.4,
        // divided by 3 output units.
        let expected = (1.0 * 2.0 + 2.0 * 0.8 + 1.4) / 3.0;
        assert!(
            (goods - expected).abs() < 0.05,
            "expected {:.3}, got {:.3}",
            expected,
            goods
        );
        assert!(goods < economy.registry.base_price(ITEM_GOODS));
    }

    #[test]
    fn shortages_raise_prices_and_the_basket_index() {
        let mut economy = Economy::new(61);
        let input = TribeEconomyInput {
            tribe_id: 1,
            population: 300,
            era: 1,
            markets: 0,
            farms: 0,
            food_stock: 0.0,
            agri_food_supply: 0.0,
            ..TribeEconomyInput::default()
        };
        let before = economy.tribes.get(&1).map(|t| t.cpi).unwrap_or(1.0);
        for _ in 0..8 {
            economy.step(std::slice::from_ref(&input), 2.0, 1.0);
        }
        let te = economy.tribes.get(&1).unwrap();
        assert!(te.cpi > before, "basket must inflate: {} -> {}", before, te.cpi);
        assert!(te.inflation > 0.0, "annualised inflation must be positive");
        let food = te.market.book(ITEM_FOOD).unwrap();
        assert!(food.price > food.base_price, "food must clear above reference");
        let report = economy.shortage_report(1);
        assert!(
            report.iter().any(|(item, _, _, _)| *item == ITEM_FOOD),
            "food shortage must be reported: {:?}",
            report
        );
        assert!(economy.ledger.audit());
    }

    #[test]
    fn inflation_uses_the_real_elapsed_interval() {
        // Fast-forward can pass a whole year to one economy step while the
        // price dynamics stay clamped to 8 days. Annualising by that clamped
        // step used to invent four-digit inflation in a stable market.
        let mut economy = Economy::new(63);
        let input = TribeEconomyInput {
            tribe_id: 1,
            population: 300,
            era: 1,
            markets: 0,
            farms: 0,
            food_stock: 0.0,
            agri_food_supply: 0.0,
            ..TribeEconomyInput::default()
        };
        economy.step(std::slice::from_ref(&input), 365.0, 1.0);
        let te = economy.tribes.get(&1).unwrap();
        let one_year = te.cpi / te.cpi_prev.max(1e-6) - 1.0;
        let expected = (one_year * 0.3).clamp(-0.95, 9.0);
        assert!(
            (te.inflation - expected).abs() < 1e-4,
            "inflation {:.4} should follow the yearly CPI change {:.4}",
            te.inflation,
            expected
        );
        assert!(
            te.inflation.abs() < 1.0,
            "a single yearly step reported {:.0}% inflation",
            te.inflation * 100.0
        );
    }

    #[test]
    fn full_economy_step_conserves_money_and_attributes_every_mint() {
        let mut economy = Economy::new(67);
        let inputs = vec![
            TribeEconomyInput {
                tribe_id: 1,
                population: 140,
                era: 2,
                farms: 4,
                workshops: 2,
                markets: 1,
                food_stock: 90.0,
                wood_stock: 90.0,
                ore_stock: 90.0,
                goods_stock: 40.0,
                center_x: 200.0,
                center_y: 300.0,
                ..TribeEconomyInput::default()
            },
            TribeEconomyInput {
                tribe_id: 2,
                population: 90,
                era: 2,
                workshops: 1,
                markets: 1,
                food_stock: 20.0,
                wood_stock: 9.0,
                ore_stock: 9.0,
                goods_stock: 3.0,
                center_x: 900.0,
                center_y: 320.0,
                ..TribeEconomyInput::default()
            },
        ];
        for id in [1, 2] {
            economy.ledger.mint_from(
                AccountId::Treasury(id),
                50_000,
                MintSource::Tax,
            );
            economy.ensure_tribe(id, 0.15);
            economy.ensure_tribe(id, 0.15).market.stock.add(ITEM_FOOD, 50.0);
            economy.ensure_tribe(id, 0.15).market.stock.add(ITEM_GOODS, 25.0);
            economy.ensure_tribe(id, 0.15).market.stock.add(ITEM_WOOD, 50.0);
            economy.ensure_tribe(id, 0.15).market.stock.add(ITEM_ORE, 50.0);
        }
        for _ in 0..20 {
            economy.step(&inputs, 2.0, 5.0);
            assert!(economy.ledger.audit(), "ledger audit failed mid-run");
            assert_eq!(economy.ledger.total(), economy.ledger.issued());
            assert_eq!(
                economy.ledger.sources().map(|(_, v)| v).sum::<Money>(),
                economy.ledger.minted()
            );
        }
        assert!(
            economy.stats.chain_output > 0.0 || economy.stats.bankruptcies > 0,
            "the production chain should actually run"
        );
    }

    #[test]
    fn insolvent_firm_bankrupts_and_inventory_is_liquidated() {
        let mut economy = Economy::new(71);
        economy.ensure_tribe(1, 0.1);
        economy.ledger.mint_from(AccountId::Treasury(1), 100_000, MintSource::Tax);
        let firm = economy.found_firm(1, FirmKind::Workshop, 3, 400, 200);
        // No wood or ore reaches the market, so the workshop only pays wages.
        for _ in 0..12 {
            economy.settle_firm(firm, 1.0);
            economy.process_bankruptcies(1);
        }
        assert!(
            economy.firms.iter().all(|f| f.id != firm),
            "insolvent firm must exit"
        );
        assert!(economy.stats.bankruptcies >= 1);
        assert!(economy.stats.losses > 0);
        assert!(economy.ledger.audit());
        assert_eq!(economy.ledger.total(), economy.ledger.issued());
    }

    #[test]
    fn missing_inputs_are_reported_as_a_supply_chain_bottleneck() {
        let mut economy = Economy::new(73);
        economy.ensure_tribe(1, 0.1);
        economy.ledger.mint_from(AccountId::Treasury(1), 20_000, MintSource::Tax);
        let firm = economy.found_firm(1, FirmKind::Workshop, 2, 100, 2_000);
        let settlement = economy.settle_firm(firm, 1.0).expect("settles");
        assert_eq!(settlement.produced, 0.0);
        assert!(settlement.input_short);
        assert!(settlement.capacity > 0.0);
        assert_eq!(settlement.batches, 0.0);
        assert!(economy.firms[0].input_short);
        assert_eq!(economy.stats.input_shortages, 1);
        assert!(economy.ledger.audit());
    }

    // -- route risk, tariffs and determinism --------------------------------

    fn price_gap(economy: &mut Economy, cheap: u32, dear: u32) {
        for _ in 0..5 {
            let a = economy.ensure_tribe(cheap, 0.1);
            a.market.record_supply(ITEM_GOODS, 40.0);
            a.market.record_demand(ITEM_GOODS, 4.0);
            a.market.step(1.0);
            let b = economy.ensure_tribe(dear, 0.1);
            b.market.record_supply(ITEM_GOODS, 2.0);
            b.market.record_demand(ITEM_GOODS, 40.0);
            b.market.step(1.0);
        }
        economy.ensure_tribe(cheap, 0.1).market.stock.add(ITEM_GOODS, 10.0);
    }

    #[test]
    fn route_risk_destroys_cargo_but_never_creates_money() {
        let mut economy = Economy::new(79);
        economy.ensure_tribe(1, 0.1);
        economy.ensure_tribe(2, 0.1);
        economy.ledger.mint_from(AccountId::Treasury(1), 20_000, MintSource::Tax);
        economy.ledger.mint_from(AccountId::Treasury(2), 20_000, MintSource::Tax);
        economy.ensure_tribe(1, 0.1).center_x = 100.0;
        economy.ensure_tribe(2, 0.1).center_x = 1_100.0;
        price_gap(&mut economy, 1, 2);
        let id = economy.plan_route(1, 2, ITEM_GOODS).expect("route");
        let idx = economy.routes.iter().position(|r| r.id == id).unwrap();
        assert!(economy.routes[idx].risk > 0.0, "distance must create risk");
        economy.routes[idx].risk = 1.0;
        let supply_before = economy.ledger.total();
        let dest_before = economy.ensure_tribe(2, 0.1).market.stock.amount(ITEM_GOODS);
        let report = economy.execute_route(idx).expect("route executes");
        assert!(report.lost > 0.0, "risky trip must lose cargo");
        assert!(report.quantity < 8.0);
        let dest_after = economy.ensure_tribe(2, 0.1).market.stock.amount(ITEM_GOODS);
        assert!((dest_after - dest_before - report.quantity).abs() < 1e-3);
        assert_eq!(economy.ledger.total(), supply_before);
        assert!(economy.ledger.audit());
        assert!(economy.stats.cargo_lost > 0.0);
    }

    #[test]
    fn route_tariff_is_collected_by_the_importing_treasury() {
        let mut economy = Economy::new(83);
        economy.ensure_tribe(1, 0.1);
        economy.ensure_tribe(2, 0.1);
        economy.ledger.mint_from(AccountId::Treasury(1), 20_000, MintSource::Tax);
        economy.ledger.mint_from(AccountId::Treasury(2), 20_000, MintSource::Tax);
        price_gap(&mut economy, 1, 2);
        let id = economy.plan_route(1, 2, ITEM_GOODS).expect("route");
        let idx = economy.routes.iter().position(|r| r.id == id).unwrap();
        economy.routes[idx].risk = 0.0;
        assert!(economy.routes[idx].expected_margin > 0);
        let tariff_before = economy.tribes[&2].tax_tariff;
        let report = economy.execute_route(idx).expect("route executes");
        assert!(report.tariff > 0, "a positive tariff must be charged");
        assert_eq!(report.lost, 0.0);
        assert_eq!(
            economy.tribes[&2].tax_tariff - tariff_before,
            report.tariff
        );
        assert_eq!(economy.stats.tariffs, report.tariff);
        assert_eq!(economy.ledger.total(), economy.ledger.issued());
        assert!(economy.ledger.audit());
    }

    #[test]
    fn economy_step_is_deterministic_for_the_same_seed_and_inputs() {
        let inputs = vec![
            TribeEconomyInput {
                tribe_id: 1,
                population: 120,
                era: 2,
                farms: 3,
                workshops: 2,
                markets: 1,
                food_stock: 60.0,
                wood_stock: 40.0,
                ore_stock: 40.0,
                goods_stock: 20.0,
                center_x: 300.0,
                center_y: 400.0,
                ..TribeEconomyInput::default()
            },
            TribeEconomyInput {
                tribe_id: 2,
                population: 80,
                era: 1,
                workshops: 1,
                markets: 1,
                food_stock: 10.0,
                wood_stock: 8.0,
                ore_stock: 6.0,
                goods_stock: 2.0,
                center_x: 800.0,
                center_y: 420.0,
                ..TribeEconomyInput::default()
            },
        ];
        let run = || {
            let mut economy = Economy::new(97);
            for id in [1, 2] {
                economy.ledger.mint_from(
                    AccountId::Treasury(id),
                    30_000,
                    MintSource::Tax,
                );
                economy.ensure_tribe(id, 0.1);
                economy.ensure_tribe(id, 0.1).market.stock.add(ITEM_GOODS, 15.0);
            }
            for _ in 0..15 {
                economy.step(&inputs, 2.0, 9.0);
            }
            let prices: Vec<f32> = economy
                .tribes
                .values()
                .flat_map(|t| t.market.books.values().map(|b| b.price).collect::<Vec<_>>())
                .collect();
            (
                prices,
                economy.tribes[&1].cpi,
                economy.ledger.total(),
                economy.firms.len(),
                economy.routes.len(),
            )
        };
        let a = run();
        let b = run();
        assert_eq!(a.0, b.0, "prices must be deterministic");
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
        assert_eq!(a.3, b.3);
        assert_eq!(a.4, b.4);
    }
}
