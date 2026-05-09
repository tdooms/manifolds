import { expect, test } from "@playwright/test";

// End-to-end smoke covering the data shape contracts that ``svelte-check``
// can't see: actually navigating routes, mounting the WebGL canvas, opening
// HoverCard popups, and asserting the model/AE breadcrumb facts ship through.

test("landing renders, sidebar lists curated composites", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("canvas").first()).toBeVisible();
  await expect(page.locator("aside")).toContainText(/Curated|matches/);
});

test("model + AE breadcrumb hovers expose real facts", async ({ page }) => {
  await page.goto("/");

  // Two dropdown triggers in the breadcrumb, in fixed order: model, AE.
  // Indexing dodges a name collision — "layer 18" appears both in the AE
  // breadcrumb label and inside the AE tooltip's "hook" row.
  const triggers = page.locator("nav[aria-label=breadcrumb] .dropdown > [role=button]");

  await triggers.nth(0).hover();
  const modelTip = triggers.nth(0).locator("xpath=..").locator(".dropdown-content");
  await expect(modelTip).toContainText("model");
  await expect(modelTip).toContainText("layers");
  await expect(modelTip).toContainText("d_model");
  await expect(modelTip).toContainText("vocab");

  await page.mouse.move(0, 0);                                               // close model hover
  await triggers.nth(1).hover();
  const aeTip = triggers.nth(1).locator("xpath=..").locator(".dropdown-content");
  await expect(aeTip).toContainText("autoencoder");
  await expect(aeTip).toContainText("kind");
  await expect(aeTip).toContainText("hoyer");
});

test("composite route mounts manifold + search routes home", async ({ page }) => {
  await page.goto("/composite/00711");
  const manifold = page.locator('[data-record-target="manifold"] canvas');
  await expect(manifold).toBeVisible({ timeout: 10_000 });

  // Type into the navbar search; URL captures the query.
  await page.locator('header input[aria-label="search composite descriptions"]').fill("the");
  await expect(page).toHaveURL(/\?q=the/);
});

test("bottom-bar toggles flip aria-pressed on click", async ({ page }) => {
  await page.goto("/composite/00711");
  await expect(page.locator('[data-record-target="manifold"] canvas'))
    .toBeVisible({ timeout: 10_000 });

  // Each toggle: click → aria-pressed flips → click → flips back. This guards
  // against regressing into wrapping a button in HoverCard, which silently
  // absorbs clicks (see HoverCard.svelte's design-rule comment).
  for (const label of ["toggle auto-rotate", "toggle eigenvalue axes"]) {
    const btn = page.locator(`button[aria-label="${label}"]`);
    await expect(btn).toHaveAttribute("aria-pressed", "false");
    await btn.click();
    await expect(btn).toHaveAttribute("aria-pressed", "true");
    await btn.click();
    await expect(btn).toHaveAttribute("aria-pressed", "false");
  }
});

test("no uncaught client-side errors on landing or composite", async ({ page }) => {
  const errors: string[] = [];
  // ``pageerror`` fires on uncaught exceptions only — not on fetch 404s, which
  // appear as ``console.error`` and may include the optional ``cluster.json``
  // miss handled by the loader's ``.catch(() => null)``.
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("/");
  await page.waitForLoadState("networkidle");
  await page.goto("/composite/00711");
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(500);                                            // give RAF a few ticks

  expect(errors).toEqual([]);
});
