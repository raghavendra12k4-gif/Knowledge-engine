-- Add cell bounding boxes to table_cells for precise cell locators.
ALTER TABLE table_cells ADD COLUMN bbox TEXT;
