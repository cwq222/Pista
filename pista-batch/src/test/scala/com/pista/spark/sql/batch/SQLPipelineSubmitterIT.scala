package com.pista.spark.sql.batch

import com.pista.spark.sql.test.container.ContainerSuite

import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util

/** Exercises pipeline mode through the packaged spark-submit entry point. */
class SQLPipelineSubmitterIT extends BatchSubmitterIT {
  test("a configured pipeline prints only the final query result") {
    val result = submitResult(
      """SELECT 'first_result' AS pipeline_value;
        |SELECT 'final_result' AS pipeline_value""".stripMargin,
      Map("spark.pista.pipeline.enabled" -> "true", "spark.pista.output.format" -> "console"))
    assert(result.getExitCode == 0, result.getStderr)
    val rows = result.getStdout.split("\n").map(_.trim).filter(_.startsWith("|"))
    assert(rows.count(_.contains("final_result")) == 1)
    assert(!rows.exists(_.contains("first_result")))
  }

  test("packaged SQL writes Hive, overwrites old rows, and cleans staging files on success") {
    val table = uniqueHiveTable("pista_hive_overwrite")
    try {
      val result = submitResult(
        s"""CREATE TABLE default.$table (id INT, value STRING) USING hive;
           |INSERT INTO default.$table VALUES (1, 'old'), (2, 'old');
           |INSERT OVERWRITE TABLE default.$table SELECT id, value FROM VALUES (1, 'new'), (2, 'new'), (3, 'new') AS source(id, value);
           |SELECT id, value FROM default.$table ORDER BY id""".stripMargin,
        Map("spark.pista.output.format" -> "console"))
      assert(result.getExitCode == 0, result.getStderr)
      val rows = result.getStdout.split("\n").map(_.replaceAll("\\s", "")).filter(_.startsWith("|")).toSeq
      assert(rows == Seq("|id|value|", "|1|new|", "|2|new|", "|3|new|"))
      assert(stagingDirectories() == 0)
    } finally {
      val drop = submitResult(s"DROP TABLE IF EXISTS default.$table", Map.empty[String, String])
      assert(drop.getExitCode == 0, drop.getStderr)
    }
    assert(stagingDirectories() == 0)
  }

  test("packaged YAML pipelines read a Hive table and fit MLlib stages before console delivery") {
    val table = uniqueHiveTable("pista_hive_mllib")
    val yaml = Files.createTempFile("pista-it-hive-mllib-", ".yaml")
    ContainerSuite.registerPath(yaml)
    try {
      val setup = submitResult(
        s"""CREATE TABLE default.$table (id INT, category STRING, flux DOUBLE) USING hive;
           |INSERT INTO default.$table VALUES (1, 'b', 10.0), (2, 'a', NULL), (3, 'b', 30.0)""".stripMargin,
        Map("spark.pista.output.format" -> "console"))
      assert(setup.getExitCode == 0, setup.getStderr)
      Files.write(yaml,
        s"""input: {table: default.$table}
           |transformation:
           |  stages:
           |    - name: Imputer
           |      params: {inputCols: [flux], outputCols: [flux_filled], strategy: mean}
           |    - name: StringIndexer
           |      params: {inputCol: category, outputCol: category_idx, stringOrderType: alphabetAsc}
           |output:
           |  format: console
           |  columns: [id, flux_filled, category_idx]
           |  options: {numRows: 10}
           |""".stripMargin.getBytes(StandardCharsets.UTF_8))
      val conf = new util.HashMap[String, String]()
      conf.put("spark.pista.pipeline.config", yaml.getFileName.toString)

      val result = sparkRuntime.submitResult(None, util.Collections.emptyMap[String, String](),
        conf, Seq(yaml))

      assert(result.getExitCode == 0, result.getStderr)
      val rows = result.getStdout.split("\n").map(_.replaceAll("\\s", "")).filter(_.startsWith("|")).toSeq
      assert(rows.head == "|id|flux_filled|category_idx|")
      assert(rows.tail.toSet == Set("|1|10.0|1.0|", "|2|20.0|0.0|", "|3|30.0|1.0|"))
    } finally {
      val drop = submitResult(s"DROP TABLE IF EXISTS default.$table", Map.empty[String, String])
      assert(drop.getExitCode == 0, drop.getStderr)
    }
  }

  private def uniqueHiveTable(prefix: String): String =
    s"${prefix}_${java.util.UUID.randomUUID().toString.replace("-", "").take(8)}"

  private def stagingDirectories(): Int = {
    val result = sparkRuntime.execInContainer(
      "bash", "-lc", "find /opt/spark/work-dir/spark-warehouse -maxdepth 4 -type d -name _temporary | wc -l")
    assert(result.getExitCode == 0, result.getStderr)
    result.getStdout.trim.toInt
  }
}
